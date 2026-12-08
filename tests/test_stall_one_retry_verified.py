from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from itercomp.backends.base import GenerationFailure
from itercomp.config import compression_settings, load_config
from itercomp.prompt_builder import load_prompts, prompt_hashes
from itercomp.schemas import Paragraph
from tests.test_core import ROOT, compression, config, sample
from tests.test_stall_explore import ANSWERABLE
from tests.test_stall_one_retry import PREVIOUS, REWRITE_QUERY, follow_up, rewrite
from tests.test_stall_sweep import sweep


class VerifiedRetryTests(unittest.TestCase):
    def settings(self):
        c = config()
        c.itercomp.stall_policy = "one_retry_verified"
        c.embedding.mock_representations[PREVIOUS] = {"dense": [1.0, 0.0], "lexical": {}}
        return c

    def test_checks_at_most_five_unseen_percentile_hits_and_keeps_one(self):
        c = self.settings()
        c.itercomp.max_iterations = 2
        known, birthplace, distractor = sample().paragraphs
        extras = tuple(Paragraph(i, "", f"This is distractor number {i}.") for i in range(20, 27))
        for paragraph in (distractor, *extras):
            c.embedding.mock_representations[paragraph.paragraph_text] = {"dense": [0.0, 1.0], "lexical": {}}
        question = replace(sample(), paragraphs=(known, distractor, birthplace, *extras))

        responses = [follow_up(PREVIOUS), rewrite(REWRITE_QUERY), "S2\n", ANSWERABLE]
        pipeline, _, backend = compression(c, responses)
        row = pipeline.compress(question)
        self.assertIsNone(row["error"])
        attempt = row["stall_rewrite"]
        verification = attempt["verification"]
        self.assertEqual(verification["candidate_evidence_ids"],
                         ["p12_s0", "p7_s0", "p20_s0", "p21_s0", "p22_s0"])
        self.assertEqual((verification["outcome"], verification["selected_evidence_id"]), ("accepted", "p7_s0"))
        self.assertEqual(attempt["new_evidence_ids"], ["p7_s0"])
        self.assertEqual(row["selected_evidence_ids"], ["p3_s0", "p7_s0"])
        self.assertEqual(row["iterations"], 2)
        self.assertEqual(row["controller_llm_calls"], 4)
        self.assertEqual(row["controller_calls"][verification["controller_call_index"]]["call_type"], "stall_verify")
        self.assertEqual(row["iteration_trace"][-1]["stall_action"], "one_retry_verified")
        prompt = backend.messages[2][0]["content"]
        self.assertIn(f"Follow-up: {REWRITE_QUERY}", prompt)
        self.assertIn("S2: Alice was born in Paris.", prompt)
        self.assertNotIn("The author of Book X is Alice.", prompt)
        self.assertNotIn(extras[3].paragraph_text, prompt)
        self.assertNotIn(distractor.paragraph_text, backend.messages[3][0]["content"])

        c.itercomp.stall_policy = "one_retry"
        original, _, _ = compression(c, [*responses[:2], ANSWERABLE])
        plain = original.compress(question)
        self.assertEqual(attempt["rewritten_retrieved_evidence_ids"],
                         plain["stall_rewrite"]["rewritten_retrieved_evidence_ids"])
        self.assertGreater(len(plain["stall_rewrite"]["new_evidence_ids"]), 5)

    def test_declines_malformed_replies_and_generation_errors_keep_prior_context(self):
        for reply, outcome in (("NONE", "none"), ("S2", "invalid_response"),
                               ("S1 because ...", "invalid_response"), (None, "generation_error")):
            with self.subTest(outcome=outcome, reply=reply):
                pipeline, _, backend = compression(
                    self.settings(), [follow_up(PREVIOUS), rewrite(REWRITE_QUERY), reply])
                ordinary = backend.generate

                def generate(messages):
                    if reply is None and "Candidate sentences:" in messages[0]["content"]:
                        raise GenerationFailure("failed verifier", input_tokens=100)
                    return ordinary(messages)

                with patch.object(backend, "generate", side_effect=generate):
                    row = pipeline.compress(sample())
                self.assertIsNone(row["error"])
                self.assertEqual((row["stop_reason"], row["iterations"], row["controller_llm_calls"]),
                                 ("no_progress", 1, 3))
                self.assertEqual(row["stall_rewrite"]["outcome"], "verification_rejected")
                self.assertEqual(row["stall_rewrite"]["verification"]["outcome"], outcome)
                self.assertIsNone(row["stall_rewrite"]["verification"]["selected_evidence_id"])
                self.assertEqual(row["selected_evidence_ids"], ["p3_s0"])

    def test_skips_verifier_without_new_candidates_and_at_later_stalls(self):
        c = self.settings()
        c.embedding.mock_representations[REWRITE_QUERY] = c.embedding.mock_representations[PREVIOUS]
        pipeline, _, _ = compression(c, [follow_up(PREVIOUS), rewrite(REWRITE_QUERY)])
        row = pipeline.compress(sample())
        self.assertIsNone(row["error"])
        self.assertEqual(row["stall_rewrite"]["outcome"], "no_new_evidence")
        self.assertNotIn("verification", row["stall_rewrite"])
        self.assertEqual(row["controller_llm_calls"], 2)

        pipeline, _, _ = compression(
            self.settings(), [follow_up(PREVIOUS), rewrite(REWRITE_QUERY), "S1", follow_up(PREVIOUS)])
        row = pipeline.compress(sample())
        self.assertIsNone(row["error"])
        self.assertEqual(row["stall"]["detected_at_iteration"], 3)
        self.assertEqual(row["controller_llm_calls"], 4)
        self.assertEqual(sum(call.get("call_type") == "stall_verify" for call in row["controller_calls"]), 1)

    def test_verified_profile_and_staged_sweep(self):
        cfg = load_config(ROOT / "configs/itercomp_stall_one_retry_verified.yaml")
        hashes = prompt_hashes(load_prompts(cfg))
        settings = compression_settings(cfg, "itercomp", hashes)
        self.assertEqual(settings["verification_shortlist_size"], 5)
        self.assertEqual(settings["verification_prompt_sha256"], hashes["controller_verify"])
        self.assertEqual(settings["rewrite_prompt_sha256"], hashes["controller_rewrite"])

        c = self.settings()
        c.controller.mock_responses = [follow_up(PREVIOUS), rewrite(REWRITE_QUERY), "S1", ANSWERABLE]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg_path = root / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(asdict(c)), encoding="utf-8")
            split = root / "data" / "calibration"
            split.mkdir(parents=True)
            for filename in ("inputs.jsonl", "gold.jsonl"):
                (split / filename).write_bytes((ROOT / "tests/fixtures" / filename).read_bytes())
            with redirect_stdout(StringIO()):
                results = sweep.main(["--config", str(cfg_path), "--data-dir", str(split.parent),
                                      "--output-root", str(root / "out"), "--runs", "one_retry_verified"])
            result = results[0]
            self.assertEqual(result["answer_em"], 1)
            self.assertEqual(result["verification_outcomes"], {"accepted": 1})
            self.assertGreater(result["verification_llm_tokens_per_question"], 0)
            self.assertGreater(result["total_llm_tokens"], result["verification_llm_tokens_per_question"])
            self.assertEqual(result["verification_shortlist_hop_phrases"], 1)
            self.assertEqual(result["first_stall_recovered_hop_phrases"], 1)
            self.assertTrue((root / "out/sweep_summary.csv").is_file())

    def test_verification_without_rewriting_checks_below_cutoff_only_once(self):
        c = self.settings()
        c.itercomp.stall_policy = "verified"
        c.embedding.mock_representations[REWRITE_QUERY] = c.embedding.mock_representations[PREVIOUS]
        for choice in ("S1", "NONE"):
            with self.subTest(choice=choice):
                responses = [follow_up(REWRITE_QUERY), choice, follow_up(REWRITE_QUERY)]
                pipeline, _, backend = compression(c, responses)
                row = pipeline.compress(sample())
                self.assertIsNone(row["error"])
                self.assertNotIn("stall_rewrite", row)
                self.assertEqual(row["stop_reason"], "no_progress")
                verification = row["stall_verification"]
                self.assertEqual(verification["query"], REWRITE_QUERY)
                self.assertEqual(verification["retrieved_evidence_ids"], ["p3_s0"])
                self.assertEqual(verification["candidate_evidence_ids"], ["p7_s0", "p12_s0"])
                self.assertEqual(row["controller_calls"][1]["call_type"], "stall_verify")
                self.assertIn(f"Follow-up: {REWRITE_QUERY}", backend.messages[1][0]["content"])
                self.assertEqual(sum(call.get("call_type") == "stall_verify"
                                     for call in row["controller_calls"]), 1)
                if choice == "S1":
                    step = row["iteration_trace"][1]
                    self.assertEqual(step["stall_action"], "verified")
                    self.assertEqual(step["new_evidence_ids"], ["p7_s0"])
                    self.assertEqual(row["stall"]["detected_at_iteration"], 3)
                    self.assertEqual(row["embedding"]["encoded_texts"], 6)
                else:
                    self.assertEqual(row["selected_evidence_ids"], ["p3_s0"])
                    self.assertEqual(row["stall"]["detected_at_iteration"], 2)
                    self.assertEqual(row["embedding"]["encoded_texts"], 5)

    def test_stop_and_verification_only_run_and_score_side_by_side(self):
        c = self.settings()
        c.itercomp.stall_policy = "verified"
        c.embedding.mock_representations[REWRITE_QUERY] = c.embedding.mock_representations[PREVIOUS]
        c.controller.mock_responses = [follow_up(REWRITE_QUERY), "S1", ANSWERABLE]
        hashes = prompt_hashes(load_prompts(c))
        settings = compression_settings(c, "itercomp", hashes)
        self.assertEqual(settings["verification_prompt_sha256"], hashes["controller_verify"])
        self.assertNotIn("rewrite_prompt_sha256", settings)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = root / "config.yaml"
            cfg.write_text(yaml.safe_dump(asdict(c)), encoding="utf-8")
            split = root / "data" / "calibration"
            split.mkdir(parents=True)
            for filename in ("inputs.jsonl", "gold.jsonl"):
                (split / filename).write_bytes((ROOT / "tests/fixtures" / filename).read_bytes())
            with redirect_stdout(StringIO()):
                stopped, verified = sweep.main(["--config", str(cfg), "--data-dir", str(split.parent),
                                                "--output-root", str(root / "out"), "--runs", "stop", "verified"])
            self.assertEqual((stopped["first_stalls"], verified["first_stalls"]), (1, 1))
            self.assertEqual((stopped["verification_attempts"], verified["verification_attempts"]), (0, 1))
            self.assertEqual(verified["rewrite_attempts"], 0)
            self.assertEqual(verified["verification_outcomes"], {"accepted": 1})
            self.assertEqual(verified["verification_shortlist_hop_phrases"], 1)
            self.assertEqual(verified["first_stall_recovered_hop_phrases"], 1)


if __name__ == "__main__":
    unittest.main()
