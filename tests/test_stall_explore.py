"""Stall-aware phase 2 (stall_policy=explore) on synthetic mocks only.

Fixture: three sentences, p3_s0 "The author of Book X is Alice.", p7_s0 "Alice
was born in Paris." and p12_s0 "The sky is blue.". For the original question
the ranking is p3_s0 > p7_s0 = p12_s0 (ties keep source order) and the 90th
percentile keeps only p3_s0. A follow-up that repeats the original question
therefore stalls at pass 2.
"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

from benchmark import evaluate, read_jsonl, write_jsonl
from diagnostics import diagnose
from itercomp.config import config_from_dict, load_config
from itercomp.experiment import run_compression, run_reader
from itercomp.filtering import top_unselected
from itercomp.schemas import EvidenceScore
from tests.test_core import ROOT, compression, config, sample
from tests.test_stall_policy import STALL_REPLY, read

ANSWERABLE = '{"answer":"answerable","follow_up_question":null}'


def explore_config(m=1):
    c = config()
    c.itercomp.stall_policy = "explore"
    c.itercomp.explore_top_m = m
    return c


def compress(c, responses):
    pipeline, _, backend = compression(c, responses)
    return pipeline.compress(sample()), backend


class TopUnselectedTests(unittest.TestCase):
    def test_keeps_ranking_order_and_skips_selected(self):
        ranked = [EvidenceScore(i, 0, 0, d) for i, d in (("a", .9), ("b", .8), ("c", .8), ("d", .1))]
        self.assertEqual(top_unselected(ranked, ["a"], 2), ["b", "c"])
        self.assertEqual(top_unselected(ranked, {"b"}, 3), ["a", "c", "d"])
        self.assertEqual(top_unselected(ranked, ["a", "b", "c"], 5), ["d"])
        self.assertEqual(top_unselected(ranked, ["a", "b", "c", "d"], 1), [])
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                top_unselected(ranked, [], bad)


class StallExploreTests(unittest.TestCase):
    def test_config_profile_and_validation(self):
        c = load_config(ROOT / "configs/itercomp_stall_explore.yaml")
        self.assertEqual((c.itercomp.stall_policy, c.itercomp.explore_top_m), ("explore", 2))
        self.assertEqual(c.controller.model_id, "mistralai/Mistral-7B-Instruct-v0.3")
        self.assertEqual(config().itercomp.explore_top_m, 2)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                config_from_dict({"itercomp": {"stall_policy": "explore", "explore_top_m": bad}})

    def test_explore_adds_the_missing_hop_where_the_original_stalls(self):
        original, _ = compress(config(), [STALL_REPLY, ANSWERABLE])
        explored, backend = compress(explore_config(1), [STALL_REPLY, ANSWERABLE])
        # Original: pass 2 retrieves the same sentence; the context never grows.
        self.assertEqual(original["selected_evidence_ids"], ["p3_s0"])
        self.assertTrue(original["iteration_trace"][1]["no_new_evidence"])
        # Explore: the stalled pass adds the best unselected sentence for its query.
        self.assertEqual((explored["stop_reason"], explored["iterations"], explored["explore_passes"]),
                         ("answerable", 2, 1))
        step = explored["iteration_trace"][1]
        self.assertEqual(step["stall_action"], "explore")
        self.assertEqual(step["percentile_retrieved_evidence_ids"], ["p3_s0"])
        self.assertEqual(step["explored_evidence_ids"], ["p7_s0"])
        self.assertEqual(step["retrieved_evidence_ids"], ["p3_s0", "p7_s0"])
        self.assertEqual(step["new_evidence_ids"], ["p7_s0"])
        self.assertFalse(step["no_new_evidence"])
        self.assertEqual(explored["selected_evidence_ids"], ["p3_s0", "p7_s0"])
        self.assertEqual(explored["predicted_support_idxs"], [3, 7])
        self.assertEqual(explored["compressed_context"], "The author of Book X is Alice.\nAlice was born in Paris.")
        # The controller saw the new evidence on its second call.
        self.assertIn("Alice was born in Paris.", backend.messages[1][0]["content"])
        self.assertNotIn("stall", explored)

    def test_explore_m_controls_how_many_sentences_are_added(self):
        explored, _ = compress(explore_config(2), [STALL_REPLY, ANSWERABLE])
        self.assertEqual(explored["iteration_trace"][1]["explored_evidence_ids"], ["p7_s0", "p12_s0"])
        self.assertEqual(explored["selected_evidence_ids"], ["p3_s0", "p7_s0", "p12_s0"])

    def test_repeated_stalls_explore_again_then_stop_when_the_pool_is_exhausted(self):
        explored, backend = compress(explore_config(1), [STALL_REPLY] * 5)
        self.assertEqual(explored["explore_passes"], 2)
        self.assertEqual([s.get("explored_evidence_ids") for s in explored["iteration_trace"]],
                         [None, ["p7_s0"], ["p12_s0"]])
        # Pass 4 stalls with every sentence selected: stop before a redundant call.
        self.assertEqual((explored["stop_reason"], explored["iterations"], len(backend.messages)),
                         ("no_progress", 3, 3))
        self.assertEqual(explored["stall"]["detected_at_iteration"], 4)
        self.assertTrue(explored["stall"]["candidate_pool_exhausted"])
        self.assertEqual(explored["iteration_trace"][-1]["accumulated_evidence_ids"], explored["selected_evidence_ids"])

    def test_explore_is_inert_when_every_pass_adds_evidence(self):
        original, _ = compress(config(), None)
        explored, _ = compress(explore_config(3), None)
        self.assertNotIn("explore_passes", explored)
        self.assertNotIn("stall", explored)
        for key in ("stop_reason", "iterations", "selected_evidence_ids", "compressed_context", "predicted_support_idxs"):
            self.assertEqual(explored[key], original[key], key)
        self.assertEqual([c["raw_response"] for c in explored["controller_calls"]],
                         [c["raw_response"] for c in original["controller_calls"]])

    def test_reader_answers_from_the_explored_context(self):
        explored, _ = compress(explore_config(1), [STALL_REPLY, ANSWERABLE])
        prediction = read(explored)
        self.assertEqual(prediction["predicted_answer"], "Paris")
        self.assertEqual(prediction["llm_calls"], 3)


class StallExploreStagedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs, self.gold = self.root / "inputs.jsonl", self.root / "gold.jsonl"
        write_jsonl(self.inputs, [json.loads((ROOT / "tests/fixtures/inputs.jsonl").read_text())])
        write_jsonl(self.gold, [json.loads((ROOT / "tests/fixtures/gold.jsonl").read_text())])

    def tearDown(self):
        self.temp.cleanup()

    def test_explore_artifacts_pass_validation_and_evaluators(self):
        c = explore_config(1)
        c.controller.mock_responses = [STALL_REPLY, ANSWERABLE]
        with redirect_stdout(io.StringIO()):
            artifact = run_compression(c, self.inputs, self.root / "compress")
            predictions = run_reader(c, self.inputs, artifact, self.root / "read")
            evaluate(self.gold, predictions, self.root / "scored")
            diagnose(self.gold, predictions, self.root / "diagnostics")
        row = next(read_jsonl(predictions))
        self.assertEqual((row["predicted_answer"], row["explore_passes"]), ("Paris", 1))
        overall = json.loads((self.root / "scored/summary.json").read_text())["overall"]
        self.assertEqual((overall["answer_em"], overall["all_support_recovered"]), (1, 1))
        per_iteration = (self.root / "diagnostics/per_iteration.csv").read_text().splitlines()
        self.assertEqual(len(per_iteration), 3)  # header + 2 passes

    def test_cli_overrides_reach_the_resolved_config(self):
        out = self.root / "cli"
        subprocess.run([sys.executable, str(ROOT / "scripts/run_experiment.py"), "--stage", "compress",
                        "--config", str(ROOT / "configs/mock_synthetic.yaml"), "--inputs", str(self.inputs),
                        "--stall-policy", "explore", "--explore-top-m", "3", "--percentile", "85",
                        "--output-dir", str(out)], check=True, capture_output=True, cwd=ROOT)
        resolved = yaml.safe_load((out / "resolved_config.yaml").read_text(encoding="utf-8"))["itercomp"]
        self.assertEqual((resolved["stall_policy"], resolved["explore_top_m"], resolved["percentile"]),
                         ("explore", 3, 85.0))


if __name__ == "__main__":
    unittest.main()
