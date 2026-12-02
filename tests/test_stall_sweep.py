"""scripts/run_stall_sweep.py end to end with mock models (CPU, synthetic data)."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from tests.test_core import ROOT
from tests.test_stall_explore import ANSWERABLE
from tests.test_stall_policy import STALL_REPLY

sys.path.insert(0, str(ROOT / "scripts"))
import run_stall_sweep as sweep  # noqa: E402


class StallSweepTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        split = self.root / "data" / "calibration"
        split.mkdir(parents=True)
        shutil.copy(ROOT / "tests/fixtures/inputs.jsonl", split / "inputs.jsonl")
        shutil.copy(ROOT / "tests/fixtures/gold.jsonl", split / "gold.jsonl")
        # Mock controller that stalls once (follow-up repeats the question), then says answerable.
        self.config = self.root / "mock_stall.yaml"
        self.config.write_text(
            f"extends: {(ROOT / 'configs/mock_synthetic.yaml').as_posix()}\n"
            f"controller:\n  mock_responses:\n    - '{STALL_REPLY}'\n    - '{ANSWERABLE}'\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def run_sweep(self, runs):
        out = io.StringIO()
        with redirect_stdout(out):
            results = sweep.main(["--config", str(self.config), "--split", "calibration",
                                  "--data-dir", str(self.root / "data"), "--output-root", str(self.root / "out"),
                                  "--runs", *runs])
        return {r["run"]: r for r in results}, out.getvalue()

    def test_condition_names(self):
        self.assertEqual(sweep.condition_args("stop"), ["--stall-policy", "stop"])
        self.assertEqual(sweep.condition_args("explore_m3"), ["--stall-policy", "explore", "--explore-top-m", "3"])
        self.assertEqual(sweep.condition_args("control_k87.5"), ["--stall-policy", "none", "--percentile", "87.5"])
        for bad in ("explore", "explore_m0", "control_k101", "random"):
            with self.assertRaises(ValueError):
                sweep.condition_args(bad)

    def test_all_conditions_run_score_and_resume(self):
        results, _ = self.run_sweep(["baseline", "stop", "explore_m1", "control_k85"])
        self.assertEqual(results["baseline"]["stop_reasons"], {"answerable": 1})
        self.assertEqual(results["stop"]["stop_reasons"], {"no_progress": 1})
        self.assertEqual(results["explore_m1"]["stop_reasons"], {"answerable": 1})
        self.assertEqual(results["explore_m1"]["samples_explored"], 1)
        # Explore recovers the missing hop's paragraph; the others keep one paragraph.
        self.assertEqual(results["explore_m1"]["all_support_recovered"], 1)
        self.assertEqual(results["baseline"]["all_support_recovered"], 0)
        self.assertGreater(results["explore_m1"]["compression_ratio"], results["baseline"]["compression_ratio"])
        for name in results:
            resolved = (self.root / "out" / f"calibration_{name}_full" / "compression" / "resolved_config.yaml").read_text()
            self.assertIn("stall_policy: " + {"stop": "stop", "explore_m1": "explore"}.get(name, "none"), resolved)
        summary = json.loads((self.root / "out/sweep_summary.json").read_text(encoding="utf-8"))
        self.assertEqual([r["run"] for r in summary], ["baseline", "stop", "explore_m1", "control_k85"])
        self.assertTrue((self.root / "out/sweep_summary.csv").is_file())
        # Rerunning the identical command skips finished runs.
        again, log = self.run_sweep(["baseline", "explore_m1"])
        self.assertIn("[baseline] already complete", log)
        self.assertEqual(again["explore_m1"]["answer_f1"], results["explore_m1"]["answer_f1"])

    def test_unknown_condition_fails_before_any_run(self):
        with self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
            sweep.main(["--config", str(self.config), "--data-dir", str(self.root / "data"),
                        "--output-root", str(self.root / "out"), "--runs", "explore_m1", "bogus"])
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
