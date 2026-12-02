"""Stall-aware extension: stall_policy=stop and the offline replay, on synthetic mocks only."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from benchmark import evaluate, read_jsonl, write_jsonl
from diagnostics import diagnose
from itercomp.backends.mock import MockBackend
from itercomp.config import config_from_dict, load_config
from itercomp.experiment import run_compression, run_reader
from itercomp.pipeline import ReaderPipeline
from itercomp.prompt_builder import load_prompts
from tests.test_core import ROOT, compression, config, sample

sys.path.insert(0, str(ROOT / "scripts"))
import replay_stall  # noqa: E402

# The follow-up repeats the original question, so pass 2 retrieves the same
# sentence again: no new evidence, an identical controller prompt, a stall.
STALL_REPLY = json.dumps({"answer": "unanswerable", "follow_up_question": sample().question})
SAME_EVIDENCE_FIELDS = ("selected_evidence_ids", "compressed_context", "predicted_support_idxs", "segment_catalog")


def stop_config():
    c = config()
    c.itercomp.stall_policy = "stop"
    return c


def compress(c, responses):
    pipeline, _, backend = compression(c, responses)
    return pipeline.compress(sample()), backend


def read(row):
    return ReaderPipeline(config(), load_prompts(config()), MockBackend(["Paris"])).read(row)


class StallPolicyTests(unittest.TestCase):
    def test_config_default_profile_and_validation(self):
        self.assertEqual(config().itercomp.stall_policy, "none")
        self.assertEqual(load_config(ROOT / "configs/itercomp_llama_mistral.yaml").itercomp.stall_policy, "none")
        stop = load_config(ROOT / "configs/itercomp_stall_stop.yaml")
        self.assertEqual(stop.itercomp.stall_policy, "stop")
        self.assertEqual(stop.controller.model_id, "mistralai/Mistral-7B-Instruct-v0.3")
        with self.assertRaises(ValueError):
            config_from_dict({"itercomp": {"stall_policy": "explore"}})

    def test_stop_skips_redundant_calls_and_keeps_final_evidence(self):
        original, original_backend = compress(config(), [STALL_REPLY] * 5)
        stopped, stopped_backend = compress(stop_config(), [STALL_REPLY] * 5)
        self.assertEqual((original["stop_reason"], original["iterations"], original["controller_llm_calls"]),
                         ("max_iterations", 5, 5))
        self.assertEqual((stopped["stop_reason"], stopped["iterations"], stopped["controller_llm_calls"]),
                         ("no_progress", 1, 1))
        self.assertEqual(len(original_backend.messages), 5)
        self.assertEqual(len(stopped_backend.messages), 1)
        for key in SAME_EVIDENCE_FIELDS:
            self.assertEqual(stopped[key], original[key], key)
        # The skipped prompt would have been identical to the one already judged.
        self.assertEqual(original_backend.messages[0], original_backend.messages[1])
        self.assertEqual(stopped["stall"]["detected_at_iteration"], 2)
        self.assertTrue(stopped["stall"]["repeated_query"])
        self.assertEqual(stopped["iteration_trace"][-1]["accumulated_evidence_ids"], stopped["selected_evidence_ids"])
        self.assertEqual(stopped["embedding"]["forward_calls"], original["embedding"]["forward_calls"] - 3)
        # Same context, same reader input: identical answer.
        self.assertEqual(read(stopped)["predicted_answer"], read(original)["predicted_answer"])

    def test_stop_is_inert_when_every_pass_adds_evidence(self):
        original, _ = compress(config(), None)
        stopped, _ = compress(stop_config(), None)
        self.assertNotIn("stall", stopped)
        for key in ("stop_reason", "iterations", "controller_llm_calls", *SAME_EVIDENCE_FIELDS):
            self.assertEqual(stopped[key], original[key], key)
        self.assertEqual([c["raw_response"] for c in stopped["controller_calls"]],
                         [c["raw_response"] for c in original["controller_calls"]])

    def test_replay_of_original_trace_equals_real_stop_run(self):
        original = read(compress(config(), [STALL_REPLY] * 5)[0])
        stopped = read(compress(stop_config(), [STALL_REPLY] * 5)[0])
        replayed, status = replay_stall.replay_row(original)
        self.assertEqual(status, "stalled")
        for key in ("iterations", "stop_reason", "controller_llm_calls", "controller_input_tokens",
                    "controller_output_tokens", "controller_format_warning_count", "llm_calls",
                    "predicted_answer", "predicted_answerable", *SAME_EVIDENCE_FIELDS):
            self.assertEqual(replayed[key], stopped[key], key)
        self.assertEqual([c["raw_response"] for c in replayed["controller_calls"]],
                         [c["raw_response"] for c in stopped["controller_calls"]])
        self.assertEqual([s["iteration"] for s in replayed["iteration_trace"]],
                         [s["iteration"] for s in stopped["iteration_trace"]])
        self.assertEqual(replayed["stall"]["detected_at_iteration"], stopped["stall"]["detected_at_iteration"])
        self.assertEqual(replayed["embedding"]["forward_calls"], stopped["embedding"]["forward_calls"])
        self.assertEqual(replayed["replay"]["dropped_iterations"], [2, 3, 4, 5])
        self.assertTrue(replayed["replay"]["stalled_reply_matches_previous"])
        self.assertLess(replayed["compression_seconds"], original["compression_seconds"])
        self.assertNotIn("artifact_sha256", replayed)

    def test_replay_rejects_growth_after_a_stall(self):
        row = read(compress(config(), [STALL_REPLY] * 5)[0])
        # Pretend pass 4 found new evidence after the stall at pass 2.
        row["iteration_trace"][3]["no_new_evidence"] = False
        row["iteration_trace"][3]["accumulated_evidence_ids"].append("p7_s0")
        row["selected_evidence_ids"] = row["iteration_trace"][3]["accumulated_evidence_ids"]
        with self.assertRaises(replay_stall.ContextWouldChange):
            replay_stall.replay_row(row)
        unchanged, status = replay_stall.replay_row(read(compress(config(), None)[0]))
        self.assertEqual(status, "no_stall")
        self.assertEqual(unchanged["stop_reason"], "answerable")


class StallPolicyStagedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs, self.gold = self.root / "inputs.jsonl", self.root / "gold.jsonl"
        write_jsonl(self.inputs, [json.loads((ROOT / "tests/fixtures/inputs.jsonl").read_text())])
        write_jsonl(self.gold, [json.loads((ROOT / "tests/fixtures/gold.jsonl").read_text())])
        self.capture = redirect_stdout(io.StringIO())
        self.capture.__enter__()

    def tearDown(self):
        self.capture.__exit__(None, None, None)
        self.temp.cleanup()

    def run_staged(self, c, name):
        c.controller.mock_responses = [STALL_REPLY] * 5
        artifact = run_compression(c, self.inputs, self.root / name / "compress")
        return run_reader(c, self.inputs, artifact, self.root / name / "read")

    def score(self, predictions, name):
        evaluate(self.gold, predictions, self.root / name / "scored")
        diagnose(self.gold, predictions, self.root / name / "diagnostics")
        return json.loads((self.root / name / "scored/summary.json").read_text())["overall"]

    def test_stop_artifacts_pass_validation_and_replay_matches(self):
        original = self.run_staged(config(), "none")
        stopped = self.run_staged(stop_config(), "stop")
        self.assertEqual(next(read_jsonl(stopped))["stop_reason"], "no_progress")
        replay_dir = self.root / "replay"
        summary = replay_stall.replay(original, replay_dir)
        self.assertEqual(summary["status_counts"], {"stalled": 1})
        self.assertEqual(summary["stop_reasons_after"], {"no_progress": 1})
        self.assertEqual((summary["before"]["controller_llm_calls"], summary["after"]["controller_llm_calls"]), (5, 1))
        self.assertLess(summary["after"]["total_llm_tokens"], summary["before"]["total_llm_tokens"])
        scores = [self.score(path, name) for path, name in
                  ((original, "s_none"), (stopped, "s_stop"), (replay_dir / "predictions.jsonl", "s_replay"))]
        for key in ("answer_em", "answer_f1", "support_f1", "compression_ratio"):
            self.assertEqual(len({s[key] for s in scores}), 1, key)
        self.assertEqual(scores[1]["llm_calls"], scores[2]["llm_calls"])
        with self.assertRaises(FileExistsError):
            replay_stall.replay(original, replay_dir)


if __name__ == "__main__":
    unittest.main()
