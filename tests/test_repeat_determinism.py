"""Software tests for scripts/check_repeat_determinism.py with scripted mock replies."""
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from itercomp.prompt_builder import load_prompts, prompt_hashes
from tests.test_core import ROOT, config

sys.path.insert(0, str(ROOT / "scripts"))
import check_repeat_determinism as crd  # noqa: E402

UNANSWERABLE = '{"answer":"unanswerable","follow_up_question":"Where was Alice born?"}'
ANSWERABLE = '{"answer":"answerable","follow_up_question":null}'


def step(iteration, context, reply):
    return {"iteration": iteration, "controller_context": context,
            "controller_calls": [{"raw_response": reply, "attempt": 1}]}


def write_results(directory):
    rows = [
        # Stalls from iteration 2: the context "B" is sent three times.
        {"id": "s1", "question": "Q1?", "error": None, "iteration_trace": [
            step(1, "A", UNANSWERABLE), step(2, "B", UNANSWERABLE),
            step(3, "B", UNANSWERABLE), step(4, "B", UNANSWERABLE)]},
        # Failed samples carry no trace and are skipped.
        {"id": "s2", "question": "Q2?", "error": {"type": "ValueError", "message": "bad JSON"}},
        # Grows every iteration: no repeated prompt.
        {"id": "s3", "question": "Q3?", "error": None, "iteration_trace": [
            step(1, "C", UNANSWERABLE), step(2, "C D", ANSWERABLE)]},
        {"id": "s4", "question": "Q4?", "error": None, "iteration_trace": [
            step(1, "E", UNANSWERABLE), step(2, "E", UNANSWERABLE)]},
    ]
    path = Path(directory) / "compression_results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def mock_config(replies):
    c = config()
    c.controller.mock_responses = list(replies)
    return c


def quiet(function, *args, **kwargs):
    with redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class RepeatDeterminismTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.results = write_results(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_contexts_seen_twice_or_more_become_units(self):
        units = {u["id"]: u for u in crd.load_repeated_prompts(self.results)}
        self.assertEqual(set(units), {"s1#it2", "s4#it1"})
        self.assertEqual(units["s1#it2"]["original_iterations"], [2, 3, 4])
        self.assertEqual(units["s1#it2"]["original_occurrences"], 3)
        self.assertEqual(units["s1#it2"]["context"], "B")
        self.assertTrue(units["s4#it1"]["original_all_identical"])

    def test_selection_is_stratified_and_seeded(self):
        units = [{"id": f"u{i}", "original_occurrences": 2 + i % 4} for i in range(40)]
        first = crd.select_units(units, 8, seed=1)
        self.assertEqual([u["id"] for u in first], [u["id"] for u in crd.select_units(units, 8, seed=1)])
        self.assertEqual(sorted(u["original_occurrences"] for u in first), [2, 2, 3, 3, 4, 4, 5, 5])

    def test_identical_replies_report_no_difference(self):
        summary = quiet(crd.run, mock_config([UNANSWERABLE] * 3), self.results, self.dir / "out", repeats=3)
        counts = summary["counts"]
        self.assertEqual((counts["prompts"], counts["calls"], counts["calls_identical_to_saved"]), (2, 6, 6))
        self.assertEqual(counts["prompts_with_any_text_difference_vs_saved"], 0)
        self.assertEqual(counts["prompts_with_any_variation_within_run"], 0)
        self.assertIn("identical", summary["verdict"])

    def test_divergence_on_third_call_is_located(self):
        summary = quiet(crd.run, mock_config([UNANSWERABLE, UNANSWERABLE, ANSWERABLE]),
                        self.results, self.dir / "out", repeats=3)
        by_call = summary["by_call_index"]
        self.assertEqual([by_call[k]["differs_from_saved"] for k in ("1", "2", "3")], [0, 0, 2])
        self.assertEqual(by_call["3"]["differs_from_first_call"], 2)
        self.assertEqual(by_call["3"]["decision_differs_from_saved"], 2)
        records = [json.loads(line) for line in (self.dir / "out/results.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual({r["first_call_differing_from_saved"] for r in records}, {3})
        self.assertTrue(all(r["any_variation_within_run"] for r in records))
        self.assertIn("differ", summary["verdict"])

    def test_resume_skips_done_prompts_and_fresh_runs_refuse_existing_output(self):
        out = self.dir / "out"
        first = quiet(crd.run, mock_config([UNANSWERABLE] * 2), self.results, out, repeats=2)
        with self.assertRaises(FileExistsError):
            quiet(crd.run, mock_config([UNANSWERABLE] * 2), self.results, out, repeats=2)
        # An exhausted mock script would raise if any prompt were queried again.
        again = quiet(crd.run, mock_config([]), self.results, out, repeats=2, resume=True)
        self.assertEqual(first, again)
        with self.assertRaises(ValueError):
            quiet(crd.run, mock_config([UNANSWERABLE] * 3), self.results, out, repeats=3, resume=True)

    def test_controller_settings_are_checked_against_saved_run(self):
        c = mock_config([UNANSWERABLE] * 2)
        prompt_sha = prompt_hashes({"controller": load_prompts(c)["controller"]})["controller"]
        saved = asdict(c.controller)
        saved["device"] = "cuda:0"  # placement may differ: it is the variable under test
        meta = {"identity": {"compression_contract": {"settings": {
            "controller": saved, "controller_prompt_sha256": prompt_sha,
            "itercomp": {"answerable_follow_up_policy": c.itercomp.answerable_follow_up_policy}}}}}
        meta_path = self.dir / "run_metadata.json"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        self.assertEqual(crd.check_contract(self.results, c, prompt_sha)["mismatches"], [])
        self.assertTrue(crd.check_contract(self.results, c, prompt_sha)["verified"])

        meta["identity"]["compression_contract"]["settings"]["controller"]["model_id"] = "other/model"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "controller.model_id"):
            quiet(crd.run, c, self.results, self.dir / "out", repeats=2)
        summary = quiet(crd.run, c, self.results, self.dir / "out", repeats=2, allow_config_mismatch=True)
        self.assertEqual(summary["counts"]["prompts"], 2)


if __name__ == "__main__":
    unittest.main()
