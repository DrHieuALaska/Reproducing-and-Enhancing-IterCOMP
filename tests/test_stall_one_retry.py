from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from benchmark import read_jsonl
from itercomp.backends.base import GenerationFailure
from itercomp.prompt_builder import load_prompts, prompt_hashes
from itercomp.config import compression_settings, load_config
from tests.test_core import ROOT, compression, config, sample
from tests.test_stall_explore import ANSWERABLE
from tests.test_stall_sweep import sweep


PREVIOUS = "Who wrote Book X?"
REWRITE_QUERY = "Where was Alice born?"


def follow_up(question):
    return json.dumps({"answer": "unanswerable", "follow_up_question": question})


def rewrite(question):
    return json.dumps({"follow_up_question": question})


class OneRetryTests(unittest.TestCase):
    def settings(self, policy="one_retry"):
        c = config()
        c.itercomp.stall_policy = policy
        c.itercomp.explore_top_m = 1
        c.embedding.mock_representations[PREVIOUS] = {"dense": [1.0, 0.0], "lexical": {}}
        return c

    def run_pipeline(self, responses, c=None):
        pipeline, _, backend = compression(c or self.settings(), responses)
        return pipeline.compress(sample()), backend

    def test_rewrites_at_the_cap_and_only_judges_new_evidence(self):
        c = self.settings()
        c.itercomp.max_iterations = 2
        row, backend = self.run_pipeline([follow_up(PREVIOUS), rewrite(f" {REWRITE_QUERY} "), ANSWERABLE], c)
        self.assertIsNone(row["error"])
        self.assertEqual((row["stop_reason"], row["iterations"], row["controller_llm_calls"]), ("answerable", 2, 3))
        self.assertEqual(row["embedding"]["encoded_texts"], 6)  # three sentences and three queries
        attempt = row["stall_rewrite"]
        self.assertEqual((attempt["detected_at_iteration"], attempt["controller_call_index"], attempt["outcome"]),
                         (2, 1, "recovered"))
        self.assertEqual(attempt["new_evidence_ids"], ["p7_s0"])
        self.assertEqual(row["iteration_trace"][1]["query"], REWRITE_QUERY)
        self.assertEqual(row["iteration_trace"][1]["stall_action"], "one_retry")
        self.assertEqual(row["predicted_support_idxs"], [3, 7])
        self.assertEqual(row["controller_calls"][1]["call_type"], "stall_rewrite")
        self.assertEqual(row["controller_calls"][1]["rewritten_query"], REWRITE_QUERY)
        self.assertEqual(row["controller_input_tokens"], sum(call["input_tokens"] for call in row["controller_calls"]))
        prompt = backend.messages[1][0]["content"]
        for text in (sample().question, PREVIOUS, "The author of Book X is Alice."):
            self.assertIn(text, prompt)
        self.assertNotIn(sample().id, prompt)
        self.assertNotIn("Alice was born in Paris.", prompt)
        self.assertTrue(prompt.rstrip().endswith('{"follow_up_question": "your new search question"}'))
        self.assertNotIn('"answer":', prompt)
        self.assertIn("Alice was born in Paris.", backend.messages[2][0]["content"])

    def test_second_stall_stops_in_both_once_policies(self):
        for policy, responses in [
            ("one_retry", [follow_up(PREVIOUS), rewrite(REWRITE_QUERY), follow_up(PREVIOUS)]),
            ("explore_once", [follow_up(PREVIOUS), follow_up(PREVIOUS)]),
        ]:
            with self.subTest(policy=policy):
                row, _ = self.run_pipeline(responses, self.settings(policy))
                self.assertIsNone(row["error"])
                self.assertEqual((row["stop_reason"], row["iterations"]), ("no_progress", 2))
                self.assertEqual(row["controller_llm_calls"], len(responses))
                self.assertEqual(row["stall"]["detected_at_iteration"], 3)
                self.assertEqual(row["selected_evidence_ids"], ["p3_s0", "p7_s0"])

    def test_failed_rewrites_keep_prior_evidence_without_another_call(self):
        for reply, outcome, encoded in [
            ("prose instead of JSON", "invalid_response", 5),
            (ANSWERABLE, "invalid_response", 5),
            (follow_up(REWRITE_QUERY), "invalid_response", 5),
            (rewrite(None), "invalid_response", 5),
            (rewrite("  "), "invalid_response", 5),
            (rewrite("Who wrote book X!"), "repeated_or_empty_query", 5),
            (rewrite(sample().question), "repeated_or_empty_query", 5),
            (rewrite("Who is the author of Book X?"), "no_new_evidence", 6),
        ]:
            with self.subTest(reply=reply):
                c = self.settings()
                c.itercomp.controller_retries = 2  # JSON retries apply to ordinary judgments only.
                c.embedding.mock_representations["Who is the author of Book X?"] = c.embedding.mock_representations[PREVIOUS]
                row, _ = self.run_pipeline([follow_up(PREVIOUS), reply], c)
                self.assertIsNone(row["error"])
                self.assertEqual((row["stop_reason"], row["iterations"], row["controller_llm_calls"]),
                                 ("no_progress", 1, 2))
                self.assertEqual(row["stall_rewrite"]["outcome"], outcome)
                self.assertEqual(row["selected_evidence_ids"], ["p3_s0"])
                self.assertEqual(row["embedding"]["encoded_texts"], encoded)

    def test_generation_failure_is_logged_and_reader_can_use_prior_evidence(self):
        pipeline, _, backend = compression(self.settings(), [follow_up(PREVIOUS)])
        ordinary = backend.generate

        def generate(prompt):
            if "Previous follow-up:" in prompt[0]["content"]:
                raise GenerationFailure("failed rewrite", input_tokens=100)
            return ordinary(prompt)

        with patch.object(backend, "generate", side_effect=generate):
            row = pipeline.compress(sample())
        self.assertIsNone(row["error"])
        self.assertEqual(row["stop_reason"], "no_progress")
        self.assertEqual(row["stall_rewrite"]["outcome"], "generation_error")
        self.assertEqual(row["selected_evidence_ids"], ["p3_s0"])
        self.assertEqual(row["controller_calls"][-1]["error"], "failed rewrite")
        self.assertIsNone(row["controller_output_tokens"])

    def test_default_prompt_path_and_conditional_hash(self):
        profile = load_config(ROOT / "configs/itercomp_stall_one_retry.yaml")
        self.assertEqual(profile.itercomp.stall_policy, "one_retry")
        variants = [config(), self.settings()]
        for c in variants:
            hashes = prompt_hashes(load_prompts(c))
            settings = compression_settings(c, "itercomp", hashes)
            self.assertEqual("rewrite_prompt_sha256" in settings, c is variants[1])
        row, _ = self.run_pipeline(None)
        self.assertNotIn("stall_rewrite", row)
        self.assertEqual((row["stop_reason"], row["controller_llm_calls"]), ("answerable", 2))

    def test_staged_sweep_reports_missing_fact_recovery(self):
        c = self.settings()
        c.controller.mock_responses = [follow_up(PREVIOUS), rewrite(REWRITE_QUERY), ANSWERABLE]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(asdict(c)), encoding="utf-8")
            # The fixtures are a matched input/gold pair; the sweep expects the split directory.
            split = root / "data" / "calibration"
            split.mkdir(parents=True)
            for filename in ("inputs.jsonl", "gold.jsonl"):
                (split / filename).write_bytes((ROOT / "tests" / "fixtures" / filename).read_bytes())
            with redirect_stdout(StringIO()):
                results = sweep.main(["--config", str(path), "--data-dir", str(split.parent),
                                      "--output-root", str(root / "out"), "--runs", "stop", "one_retry"])
            stopped, retry = results
            self.assertEqual((stopped["first_stalls"], retry["first_stalls"]), (1, 1))
            self.assertEqual((stopped["first_stall_recovered_hop_phrases"],
                              retry["first_stall_recovered_hop_phrases"]), (0, 1))
            self.assertEqual(retry["rewrite_outcomes"], {"recovered": 1})
            self.assertEqual(retry["all_support_recovered"], 1)
            pred = next(read_jsonl(Path(retry["run_dir"]) / "predictions.jsonl"))
            self.assertEqual(pred["predicted_answer"], "Paris")


if __name__ == "__main__":
    unittest.main()
