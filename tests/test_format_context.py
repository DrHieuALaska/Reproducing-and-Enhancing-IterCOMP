"""Structured-context IterCOMP: context rendering, reader rerun and comparison, on synthetic data only."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from benchmark import evaluate, read_jsonl, write_jsonl
from diagnostics import diagnose
from itercomp.backends.mock import MockBackend
from itercomp.experiment import run_compression
from tests.test_core import ROOT, config

sys.path.insert(0, str(ROOT / "scripts"))
import analyze_format  # noqa: E402
import format_context as fc  # noqa: E402
import run_reader_format  # noqa: E402


def seg(pid, sid, text, title):
    return {"id": f"p{pid}_s{sid}", "paragraph_idx": pid, "sentence_idx": sid, "text": text, "title": title,
            "start_char": 0, "end_char": len(text)}


def step(iteration, new, accumulated, dual=None):
    return {"iteration": iteration, "new_evidence_ids": new, "accumulated_evidence_ids": accumulated,
            "no_new_evidence": not new,
            "ranked_evidence": [{"id": k, "semantic": 0.0, "lexical": 0.0, "dual": v} for k, v in (dual or {}).items()]}


def record():
    """Pass 1 finds Book X's second sentence and the distractor, pass 2 both Alice sentences."""
    catalog = [seg(3, 0, "The author of Book X is Alice.", "Book X"), seg(3, 1, "It sold well.", "Book X"),
               seg(7, 0, "Alice was born in Paris.", "Alice"), seg(7, 1, "She moved to Rome.", "Alice"),
               seg(12, 0, "The sky is blue.", "Weather")]
    selected = ["p3_s1", "p7_s0", "p7_s1", "p12_s0"]
    trace = [step(1, ["p3_s1", "p12_s0"], ["p3_s1", "p12_s0"], {"p12_s0": 0.7, "p3_s1": 0.5, "p7_s0": 0.1}),
             step(2, ["p7_s0", "p7_s1"], selected, {"p7_s1": 0.8, "p7_s0": 0.4, "p3_s1": 0.3})]
    return {"id": "synthetic", "question": "Where was the author of Book X born?", "method": "itercomp",
            "segment_catalog": catalog, "selected_evidence_ids": selected, "iteration_trace": trace,
            "compressed_context": "It sold well.\nAlice was born in Paris.\nShe moved to Rome.\nThe sky is blue.",
            "error": None}


EXPECTED = {
    "B": "[Book X]\nIt sold well.\n\n[Alice]\nAlice was born in Paris.\nShe moved to Rome.\n\n[Weather]\nThe sky is blue.",
    "C": "The sky is blue.\nIt sold well.\nShe moved to Rome.\nAlice was born in Paris.",
    "D": "[Weather]\nThe sky is blue.\n\n[Book X]\nIt sold well.\n\n[Alice]\nAlice was born in Paris.\nShe moved to Rome.",
}


class RenderTests(unittest.TestCase):
    def test_condition_a_reproduces_saved_context_exactly(self):
        row = record()
        self.assertEqual(fc.render(row, "A"), row["compressed_context"])
        self.assertEqual(fc.check_baseline(row), row["compressed_context"])
        row["compressed_context"] += " "
        with self.assertRaises(fc.FormatError):
            fc.check_baseline(row)

    def test_rendered_conditions(self):
        for name, text in EXPECTED.items():
            with self.subTest(condition=name):
                self.assertEqual(fc.render(record(), name), text)

    def test_every_condition_keeps_exactly_the_selected_sentences(self):
        row = record()
        catalog = {s["id"]: s["text"] for s in row["segment_catalog"]}
        wanted = sorted(catalog[s] for s in row["selected_evidence_ids"])
        for name in "ABCD":
            with self.subTest(condition=name):
                lines = [l for l in fc.render(row, name).split("\n") if l and not l.startswith("[")]
                self.assertEqual(sorted(lines), wanted)

    def test_one_title_per_paragraph(self):
        for name in "BD":
            text = fc.render(record(), name)
            titles = [l for l in text.split("\n") if l.startswith("[")]
            self.assertEqual(sorted(titles), ["[Alice]", "[Book X]", "[Weather]"])

    def test_missing_rankings_fall_back_to_source_order_within_a_pass(self):
        row = record()
        for s in row["iteration_trace"]:
            s["ranked_evidence"] = []
        self.assertEqual(fc.render(row, "C"),
                         "It sold well.\nThe sky is blue.\nAlice was born in Paris.\nShe moved to Rome.")

    def test_selected_sentence_without_a_pass_is_rejected(self):
        row = record()
        row["iteration_trace"][1]["new_evidence_ids"] = ["p7_s0"]
        with self.assertRaises(fc.FormatError):
            fc.render(row, "C")
        self.assertEqual(fc.render(row, "A"), row["compressed_context"])

    def test_stop_replay_renders_identically(self):
        full = record()
        full["iteration_trace"].append(step(3, [], full["selected_evidence_ids"], {"p3_s0": 0.9}))
        stopped = deepcopy(full)
        stopped["iteration_trace"] = stopped["iteration_trace"][:2]
        for name in "ABCD":
            self.assertEqual(fc.render(full, name), fc.render(stopped, name))

    def test_raw_condition(self):
        paragraphs = [{"idx": 3, "title": "Book X", "paragraph_text": "One."},
                      {"idx": 7, "title": "", "paragraph_text": "Two."}]
        self.assertEqual(fc.render(record(), "R", paragraphs), "[Book X]\nOne.\n\nTwo.")
        self.assertEqual(fc.render_raw(paragraphs, titles=False), "One.\nTwo.")
        with self.assertRaises(fc.FormatError):
            fc.render(record(), "R")


class ReaderRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs, self.gold = self.root / "inputs.jsonl", self.root / "gold.jsonl"
        write_jsonl(self.inputs, [json.loads((ROOT / "tests/fixtures/inputs.jsonl").read_text())])
        write_jsonl(self.gold, [json.loads((ROOT / "tests/fixtures/gold.jsonl").read_text())])
        self.capture = redirect_stdout(io.StringIO())
        self.capture.__enter__()
        self.config = config()
        self.artifacts = run_compression(self.config, self.inputs, self.root / "compress")

    def tearDown(self):
        self.capture.__exit__(None, None, None)
        self.temp.cleanup()

    def run_conditions(self, conditions, backend=None, root="formatted", c=None):
        return run_reader_format.run(c or self.config, self.artifacts, self.inputs, self.root / root, conditions,
                                     backend=backend or MockBackend(["Paris"]), log=lambda *_: None)

    def test_reader_sees_rendered_context_and_outputs_score(self):
        backend = MockBackend(["Paris"])
        paths = self.run_conditions(["A", "B", "R"], backend)
        artifact = next(read_jsonl(self.artifacts))
        prompts = [m[0]["content"] for m in backend.messages]
        self.assertIn(artifact["compressed_context"], prompts[0])
        self.assertIn(fc.render(artifact, "B"), prompts[1])
        title = json.loads(self.inputs.read_text())["paragraphs"][0]["title"]
        self.assertIn(f"[{title}]", prompts[2])
        for name, path in paths.items():
            row = next(read_jsonl(path))
            self.assertEqual(row["predicted_answer"], "Paris")
            self.assertEqual(row["context_format"]["condition"], name)
            out = self.root / f"score_{name}"
            evaluate(self.gold, path, out / "scored")
            diagnose(self.gold, path, out / "diagnostics")
            meta = json.loads((path.parent / "run_metadata.json").read_text())
            self.assertEqual(meta["status"], "complete")
        b = next(read_jsonl(paths["B"]))
        self.assertEqual(b["source_compressed_context"], artifact["compressed_context"])
        self.assertNotIn("ranked_evidence", b["iteration_trace"][0])
        self.assertEqual(next(read_jsonl(paths["R"]))["controller_llm_calls"], 0)

    def test_resume_skips_done_and_refuses_changed_settings(self):
        path = self.run_conditions(["C"])["C"]
        backend = MockBackend(["Paris"])
        self.run_conditions(["C"], backend)
        self.assertEqual(backend.messages, [])
        self.assertEqual(len(list(read_jsonl(path))), 1)
        changed = config()
        changed.reader.max_new_tokens += 1
        with self.assertRaises(ValueError):
            self.run_conditions(["C"], c=changed)

    def test_mismatched_saved_context_is_refused_before_reading(self):
        rows = list(read_jsonl(self.artifacts))
        rows[0]["compressed_context"] = rows[0]["compressed_context"][::-1]
        tampered = self.root / "tampered.jsonl"
        write_jsonl(tampered, rows)
        backend = MockBackend(["Paris"])
        with self.assertRaises(ValueError):  # artifact checksum, then the condition A check
            run_reader_format.run(self.config, tampered, self.inputs, self.root / "t", ["A"], backend=backend,
                                  log=lambda *_: None)
        self.assertEqual(backend.messages, [])


class CompareTests(unittest.TestCase):
    def test_mcnemar_exact(self):
        self.assertEqual(analyze_format.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(analyze_format.mcnemar_exact(0, 5), 2 / 32)
        self.assertAlmostEqual(analyze_format.mcnemar_exact(3, 3), 1.0)

    def test_compare_paired_counts_and_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hop_chain = [{"id": 1, "question": "a", "answer": "b", "paragraph_support_idx": 0},
                         {"id": 2, "question": "c", "answer": "Paris", "paragraph_support_idx": 1}]
            gold = [{"id": f"q{i}", "question": "Q?", "answer": "Paris", "answer_aliases": [], "answerable": True,
                     "question_decomposition": hop_chain,
                     "paragraphs": [{"idx": 0, "title": "T", "paragraph_text": "x", "is_supporting": True},
                                    {"idx": 1, "title": "U", "paragraph_text": "y", "is_supporting": True}]}
                    for i in range(4)]

            def pred(i, answer, ctx="Alice was born in Paris."):
                return {"id": f"q{i}", "predicted_answer": answer, "predicted_answerable": bool(answer),
                        "predicted_support_idxs": [0, 1], "compressed_context": ctx, "compressed_context_tokens": 10,
                        "raw_context_tokens": 100, "controller_input_tokens": 5, "controller_output_tokens": 1,
                        "reader_input_tokens": 20, "reader_output_tokens": 2}
            write_jsonl(root / "a.jsonl", [pred(0, ""), pred(1, ""), pred(2, "Paris"), pred(3, "Rome", "none")])
            write_jsonl(root / "b.jsonl", [pred(0, "Paris"), pred(1, ""), pred(2, "Paris"), pred(3, "Paris", "none")])
            result = analyze_format.compare({"A": root / "a.jsonl", "B": root / "b.jsonl"}, gold, "A",
                                            reference=root / "a.jsonl", repeats=200)
        b = result["conditions"]["B"]
        self.assertAlmostEqual(result["conditions"]["A"]["overall"]["em"], 25.0)
        self.assertAlmostEqual(b["overall"]["em"], 75.0)
        self.assertEqual((b["vs_baseline"]["em_gained"], b["vs_baseline"]["em_lost"]), (2, 0))
        self.assertEqual(b["vs_baseline"]["abstain_to_answer"], 1)
        self.assertEqual(b["baseline_refusals_with_answer_in_context"], {"n": 2, "now_answered": 1, "now_em": 1.0})
        self.assertEqual(result["baseline_reproduces_reference"]["identical"], 4)

    def test_breakdown_groups_by_baseline_context(self):
        row = record()
        gold = {"id": row["id"], "question": row["question"], "answer": "Paris", "answer_aliases": [],
                "answerable": True,
                "question_decomposition": [{"id": 1, "question": "a", "answer": "Alice", "paragraph_support_idx": 3},
                                           {"id": 2, "question": "b", "answer": "Paris", "paragraph_support_idx": 7}],
                "paragraphs": [{"idx": i, "title": "", "paragraph_text": "", "is_supporting": i in (3, 7)}
                               for i in (3, 7, 12)]}
        features = analyze_format.sample_features(row, gold)
        self.assertEqual(features, {"dangling": True, "paragraphs": 3, "all_support": True,
                                    "chain": {"source": True, "iteration": True}})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_jsonl(root / "art.jsonl", [row])
            base = {"id": row["id"], "predicted_answer": "", "predicted_answerable": False}
            write_jsonl(root / "a.jsonl", [base])
            write_jsonl(root / "b.jsonl", [{**base, "predicted_answer": "Paris", "predicted_answerable": True}])
            result = analyze_format.breakdown(root / "art.jsonl", {"A": root / "a.jsonl", "B": root / "b.jsonl"}, [gold])
        group = result["groupings"]["dangling_anaphor"]["yes"]
        self.assertEqual((group["n"], group["A"]["em"], group["B"]["em"], group["B"]["em_gained"]), (1, 0.0, 100.0, 1))
        self.assertEqual(result["groupings"]["chain_order"]["chain_kept"]["n"], 1)
        self.assertEqual(result["answer_changes"]["B"]["any_change"], 1)


if __name__ == "__main__":
    unittest.main()
