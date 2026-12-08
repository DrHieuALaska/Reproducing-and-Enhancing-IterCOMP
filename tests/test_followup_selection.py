from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from itercomp.backends.base import GenerationFailure
from itercomp.schemas import Paragraph
from tests.test_core import ROOT, compression, config, sample
from tests.test_stall_explore import ANSWERABLE
from tests.test_stall_one_retry import follow_up
from tests.test_stall_sweep import sweep


FOCUSED = "Where was Alice born?"
CHECK = "Which city was Alice born in?"


def followup_fixture(policy):
    c = config()
    c.itercomp.stall_policy = policy
    known, birthplace, distractor = sample().paragraphs
    initial = (known, distractor, Paragraph(25, "", "Alice wrote a sequel."),
               Paragraph(26, "", "Alice worked with an editor."))
    others = tuple(Paragraph(i, "", f"Alice lived in city {i}.") for i in range(20, 25))
    later = (*others[:2], birthplace, *others[2:])
    question = replace(sample(), paragraphs=initial + later)
    embeddings = {
        **dict.fromkeys((p.paragraph_text for p in initial), [1., 0., 0.]),
        **dict.fromkeys((p.paragraph_text for p in later), [0., 1., 0.]),
        birthplace.paragraph_text: [0., 1., 1.],
        question.question: [1., 0., 0.],
        FOCUSED: [0., 1., 0.],
        CHECK: [0., 0., 1.],
    }
    c.embedding.mock_representations = {text: {"dense": vector, "lexical": {}}
                                        for text, vector in embeddings.items()}
    return c, question


class FollowupSelectionTests(unittest.TestCase):
    def test_first_pass_and_gate_match_and_only_verifier_can_choose_rank_three(self):
        rows = {}
        for policy in ("stop", "followup_top2", "followup_verified"):
            c, question = followup_fixture(policy)
            replies = [follow_up(FOCUSED)]
            if policy == "followup_verified":
                replies.append("S3, S1")
            replies.extend((follow_up(CHECK), ANSWERABLE))
            pipeline, _, backend = compression(c, replies)
            row = rows[policy] = pipeline.compress(question)
            self.assertIsNone(row["error"])
            self.assertNotIn("stall_rewrite", row)
            self.assertEqual(row["iteration_trace"][0]["new_evidence_ids"],
                             ["p3_s0", "p12_s0", "p25_s0", "p26_s0"])
            self.assertEqual(row["iteration_trace"][1]["retrieved_evidence_ids"],
                             ["p20_s0", "p21_s0", "p7_s0", "p22_s0", "p23_s0", "p24_s0"])
            if policy == "followup_verified":
                self.assertEqual(row["controller_calls"][1]["call_type"], "followup_verify")
                prompt = backend.messages[1][0]["content"]
                self.assertIn(f"Follow-up: {FOCUSED}", prompt)
                self.assertIn("S3: Alice was born in Paris.", prompt)
                self.assertNotIn("Alice lived in city 24.", prompt)

        stopped, top2, verified = (rows[p] for p in ("stop", "followup_top2", "followup_verified"))
        self.assertNotIn("followup_selections", stopped)
        self.assertEqual(top2["iteration_trace"][1]["new_evidence_ids"], ["p20_s0", "p21_s0"])
        self.assertEqual(top2["iteration_trace"][2]["new_evidence_ids"], ["p7_s0"])
        self.assertEqual(verified["iteration_trace"][1]["new_evidence_ids"], ["p20_s0", "p7_s0"])
        self.assertEqual(verified["stall"]["detected_at_iteration"], 3)
        self.assertEqual(len(verified["followup_selections"]), 1)
        self.assertEqual(top2["followup_selections"][0]["candidate_evidence_ids"],
                         verified["followup_selections"][0]["candidate_evidence_ids"])
        gold = json.loads((ROOT / "tests/fixtures/gold.jsonl").read_text(encoding="utf-8"))
        metrics = sweep.followup_recovery(top2, gold)
        self.assertEqual(metrics["post_gate_queries_with_missing_phrase"], 1)
        self.assertEqual(metrics["post_gate_queries_with_phrase_hit"], 1)

    def test_valid_verifier_decline_ends_with_prior_evidence(self):
        c, question = followup_fixture("followup_verified")
        pipeline, _, _ = compression(c, [follow_up(FOCUSED), "NONE"])
        row = pipeline.compress(question)
        self.assertIsNone(row["error"])
        self.assertEqual(row["stop_reason"], "no_progress")
        self.assertEqual(row["controller_llm_calls"], 2)
        self.assertEqual(row["iterations"], 1)
        self.assertEqual(row["followup_selections"][0]["outcome"], "none")
        self.assertNotIn("fallback_evidence_ids", row["followup_selections"][0])
        self.assertEqual(row["selected_evidence_ids"], ["p3_s0", "p12_s0", "p25_s0", "p26_s0"])
        self.assertEqual(len(row["stall"]["retrieved_evidence_ids"]), 6)

    def test_malformed_reply_and_failed_generation_fall_back_to_control_selection(self):
        c, question = followup_fixture("followup_verified")
        control, _, _ = compression(replace(c, itercomp=replace(c.itercomp, stall_policy="followup_top2")),
                                    [follow_up(FOCUSED), ANSWERABLE])
        expected = control.compress(question)["compressed_context"]
        for reply, outcome in (("S1: NONE", "invalid_response"), ("S1,S1", "invalid_response"),
                               ("S6", "invalid_response"), ("S1,S2,S3", "invalid_response"),
                               (None, "generation_error")):
            with self.subTest(reply=reply):
                replies = [follow_up(FOCUSED)]
                if reply is not None:
                    replies.append(reply)
                replies.append(ANSWERABLE)
                pipeline, _, backend = compression(c, replies)
                generate = backend.generate

                def maybe_fail(messages):
                    if reply is None and "Candidate sentences:" in messages[0]["content"]:
                        raise GenerationFailure("failed verifier", input_tokens=100)
                    return generate(messages)

                with patch.object(backend, "generate", side_effect=maybe_fail):
                    row = pipeline.compress(question)
                self.assertIsNone(row["error"])
                self.assertEqual(row["stop_reason"], "answerable")
                self.assertEqual(row["controller_llm_calls"], 3)
                selection = row["followup_selections"][0]
                self.assertEqual(selection["outcome"], outcome)
                self.assertEqual(selection["selected_evidence_ids"], [])
                self.assertEqual(selection["fallback_evidence_ids"], ["p20_s0", "p21_s0"])
                self.assertEqual(row["compressed_context"], expected)

    def test_verified_followup_scoring_includes_cost_and_query_hits(self):
        c, question = followup_fixture("followup_verified")
        c.controller.mock_responses = [follow_up(FOCUSED), "S1: NONE", ANSWERABLE]
        gold = json.loads((ROOT / "tests/fixtures/gold.jsonl").read_text(encoding="utf-8"))
        gold_paragraph_ids = {p["idx"] for p in gold["paragraphs"] if p["is_supporting"]}
        data = asdict(question)
        gold["paragraphs"] = [dict(p, is_supporting=p["idx"] in gold_paragraph_ids)
                              for p in data["paragraphs"]]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            split = root / "data/calibration"
            split.mkdir(parents=True)
            (split / "inputs.jsonl").write_text(json.dumps(data) + "\n", encoding="utf-8")
            (split / "gold.jsonl").write_text(json.dumps(gold) + "\n", encoding="utf-8")
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(asdict(c)), encoding="utf-8")
            with redirect_stdout(StringIO()):
                summary, = sweep.main(["--config", str(config_path), "--data-dir", str(split.parent),
                                       "--output-root", str(root / "out"), "--runs", "followup_verified"])
            self.assertEqual(summary["rewrite_attempts"], 0)
            self.assertEqual(summary["verification_outcomes"], {"invalid_response": 1})
            self.assertEqual(summary["followup_verifier_fallbacks"], 1)
            self.assertEqual(summary["followup_queries_with_phrase_hit"], 1)
            self.assertEqual(summary["followup_gate_passes"], 1)
            self.assertGreater(summary["verification_llm_tokens_per_question"], 0)
            self.assertGreater(summary["total_llm_tokens"], summary["verification_llm_tokens_per_question"])


if __name__ == "__main__":
    unittest.main()
