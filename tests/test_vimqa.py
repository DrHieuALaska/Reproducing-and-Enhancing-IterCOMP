"""VIMQA input isolation, paired scoring and saved experiment identities."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from itercomp.serialization import file_hash
from scripts.evaluate_vimqa_cited_reader import index_predictions, score_vimqa_row
from vi_benchmark.data import normalize, vimqa_row, vimqa_subsets, write_jsonl
from vi_benchmark.metrics import (
    SentenceAlignment, abstention_kind, answer_metrics, bootstrap_interval,
    exact_mcnemar, language,
)

ROOT = Path(__file__).resolve().parents[1]


class VimqaTests(unittest.TestCase):
    def test_subset_preparation_when_optional_edge_cases_are_absent(self):
        rows = [{"id": str(idx), "question": f"Câu hỏi {idx}?", "canonical_boolean": False,
                 "labeled_paragraphs": 1, "length_band": "short", "supporting_sentences": [(0, 0)]}
                for idx in range(6)]
        subsets = vimqa_subsets(rows, pilot_size=5, dry_size=3)
        self.assertEqual(len(subsets["dry_run_ids.json"]), 3)
        self.assertLessEqual(set(subsets["dry_run_ids.json"]), set(subsets["pilot_ids.json"]))

    def test_unicode_boolean_and_refusal(self):
        self.assertEqual(normalize("“ĐU\u0301NG” — Việt Nam…"), "đúng việt nam")
        self.assertNotEqual(normalize("ma"), normalize("má"))
        votes = answer_metrics("“Vâng!”", "đúng")
        self.assertEqual(votes, {"answer_f1": 0, "answer_em": 0, "boolean_mapped_f1": 1, "boolean_mapped_em": 1})
        self.assertEqual(answer_metrics("Vâng, tôi đồng ý", "đúng")["boolean_mapped_em"], 0)
        self.assertEqual(answer_metrics("Vâng", "Vâng")["boolean_mapped_em"], 1)
        self.assertEqual(abstention_kind(" INSUFFICIENT_INFORMATION "), "exact_sentinel")
        self.assertEqual(abstention_kind("“INSUFFICIENT_INFORMATION”"), "sentinel_variant")
        self.assertEqual(abstention_kind("Không đủ thông tin để trả lời."), "refusal_phrase")
        self.assertEqual(abstention_kind("Không"), "answered")
        self.assertEqual(language("What is the tuition at Đại học A?"), "english")
        self.assertEqual(language("Trường nào có mức học phí thấp?"), "vietnamese")

    def test_alignment_handles_split_and_merged_release_sentences(self):
        gold = {"paragraphs": [{"idx": 3, "paragraph_text": "TP. A ở đây. Đúng."}]}
        offsets = {"sentences": [{"paragraph_idx": 3, "original_sentence_idx": 4, "start_char": 0, "end_char": 12},
                                 {"paragraph_idx": 3, "original_sentence_idx": 7, "start_char": 13, "end_char": 18}]}
        alignment = SentenceAlignment(gold, offsets, [
            {"id": "p3_s0", "paragraph_idx": 3, "start_char": 0, "end_char": 3},
            {"id": "p3_s1", "paragraph_idx": 3, "start_char": 4, "end_char": 18},
        ])
        self.assertEqual(alignment.recover(["p3_s1"]), {(3, 7)})
        self.assertEqual(alignment.recover(["p3_s0", "p3_s1"]), {(3, 4), (3, 7)})
        self.assertEqual(alignment.recover(paragraphs={3}), {(3, 4), (3, 7)})

    def test_bootstrap_and_exact_mcnemar(self):
        self.assertEqual(bootstrap_interval([0.25] * 3, 10000, 42, [["a"], ["a", "b"], ["b"]]), [0.25, 0.25])
        interval = bootstrap_interval([0, 0, 1, 1], 10000, 42, [["a"], ["a"], ["b"], ["b"]])
        self.assertEqual(interval, [0.0, 1.0])
        self.assertEqual(exact_mcnemar([0] * 7 + [1], [1] * 7 + [0]),
                         {"improved": 7, "worsened": 1, "p_value": 0.0703125})

    def test_input_isolation_and_error_scoring(self):
        record = {
            "id": "q", "question": "Thủ đô?", "answer": "Hà Nội",
            "supporting_facts": {"title": ["t0"], "sent_id": [0]},
            "context": {"title": [f"t{i}" for i in range(10)], "sentences": [["Hà Nội."]] * 10},
        }
        official = {**record, "context": {"title": ["t0"], "sentences": [["Hà Nội."]]}}
        sample, gold, offsets = vimqa_row(record, official, 100)
        self.assertEqual(set(sample), {"id", "question", "paragraphs"})
        for paragraph in sample["paragraphs"]:
            self.assertEqual(set(paragraph), {"idx", "title", "paragraph_text"})
        failure = {"error": {"type": "ValueError"}, "predicted_answer": "Hà Nội"}
        scored = score_vimqa_row("orig_vi_llama", failure, gold, offsets)
        self.assertTrue(scored["error"])
        self.assertEqual(scored["answer_f1"], 0)

    def test_pairs_require_exact_id_coverage(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            for ids in (["a"], ["a", "b", "c"], ["a", "b", "b"]):
                write_jsonl(path, [{"id": rid} for rid in ids])
                with self.assertRaises(ValueError):
                    index_predictions(path, ["a", "b"])
            write_jsonl(path, [{"id": "b"}, {"id": "a"}])
            self.assertEqual(list(index_predictions(path, ["a", "b"])), ["a", "b"])

    def test_saved_report_matches_manifest_and_local_prompts(self):
        analysis = ROOT / "analysis/vimqa"
        report = json.loads((analysis / "vimqa_test1003_v1_v4.json").read_text(encoding="utf-8"))
        self.assertEqual(report["manifest_sha256"], file_hash(analysis / "vimqa_test_manifest.json"))
        self.assertEqual(report["n"], 1003)
        for name, source in report["sources"].items():
            v1 = name.startswith("orig_")
            vi_controller = name.startswith(("orig_vi_", "v4_vi_"))
            controller = "configs/prompts/controller_vi_v2.txt" if vi_controller else "src/itercomp/prompts/controller.txt"
            reader = "configs/prompts/reader_cited_facts_vi.txt"
            if v1:
                reader = "configs/prompts/reader_vimqa_vi_v2.txt" if vi_controller else "src/itercomp/prompts/reader.txt"
            self.assertEqual(source["controller_prompt_sha256"], file_hash(ROOT / controller))
            self.assertEqual(source["reader_prompt_sha256"], file_hash(ROOT / reader))
            self.assertEqual(source["stall_policy"], "none" if v1 else "stop")
            self.assertEqual(source["titles_in_retrieval"], not v1)
            self.assertEqual(source["titles_in_context"], not v1)
            self.assertEqual(source["reader_max_new_tokens"], 64 if v1 else 384)
        for model in ("llama", "qwen"):
            pair = report["comparisons"][f"v4_vi_{model}_minus_orig_vi_{model}"]
            self.assertEqual(pair["answer_f1"]["n"], report["n"])
