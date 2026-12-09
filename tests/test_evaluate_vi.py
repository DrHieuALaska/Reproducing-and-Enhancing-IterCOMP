"""CPU coverage for Vietnamese adapters, scoring, and the staged runner."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from itercomp import artifacts
from itercomp.config import config_from_dict, load_config
from itercomp.dataset import load_inputs, read_jsonl
from itercomp.decomposition import SentenceDecomposer
from itercomp.experiment import run_compression, run_reader
from itercomp.prompt_builder import load_prompts, prompt_hashes
from scripts.evaluate_vi import check_track
from vi_benchmark import metrics
from vi_benchmark.data import (
    document_prefix, normalize, vimqa_row, vimqa_subsets, vixstory_corpus, vixstory_gold, vixstory_inputs,
    write_bundle, write_jsonl,
)
from vi_benchmark.metrics import (
    SentenceAlignment, abstention_kind, answer_metrics, bootstrap_interval, exact_mcnemar, language,
)
from vi_benchmark.retrieval import rank_corpus, retrieval_summary, settings

ROOT = Path(__file__).resolve().parents[1]


def vimqa_fixture():
    titles = [f"Tiêu đề {i}" for i in range(10)]
    sentences = [["Mục A.", "Chi tiết thứ hai."]] + [[f"Đoạn văn {i}."] for i in range(1, 10)]
    row = {"id": "vi-1", "question": "Điều này đúng không?", "answer": "đúng",
           "context": {"title": titles, "sentences": sentences},
           "supporting_facts": {"title": [titles[0], titles[0]], "sent_id": [0, 1]}}
    oracle = {**row, "context": {"title": titles[:1], "sentences": sentences[:1]}}
    return vimqa_row(row, oracle, 1000)


def vixstory_fixture():
    records = []
    for idx, pid in enumerate(("CTX-A-AB-CH1", "CTX-B-CDEF-GEN22-A1", "CTX-A-AB-CH2")):
        school = pid.split("-")[1]
        records.append({"context_id": pid, "school_id": school, "school_name": f"Trường {school}",
                        "title": "Quy định", "text": f"Đại học có học phí {idx} triệu đồng."})
    corpus = vixstory_corpus(records)
    questions = [("qa-1", "Trường nào có học phí thấp?")]
    links = [records[1]["context_id"], records[2]["context_id"]]
    gold = vixstory_gold([{"id": "qa-1", "answer": "Trường B.", "hop_level": 3, "scope": "cross",
                           "context_ids": links, "contexts": [records[1], records[2]]}], corpus)
    return questions, corpus, gold, records[0]["context_id"]


class VietnameseMetricsTests(unittest.TestCase):
    def test_evaluation_sources_are_outside_the_inference_contract(self):
        with patch.object(artifacts, "file_hash", wraps=artifacts.file_hash) as hashed:
            artifacts.source_hash()
        tracked = {call.args[0].resolve() for call in hashed.call_args_list}
        self.assertIn(ROOT / "src/itercomp/pipeline.py", tracked)
        self.assertNotIn(Path(metrics.__file__).resolve(), tracked)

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
        votes = answer_metrics("“Vâng!”", "đúng", "vimqa")
        self.assertEqual(votes, {"answer_f1": 0, "answer_em": 0, "boolean_mapped_f1": 1, "boolean_mapped_em": 1})
        self.assertEqual(answer_metrics("Vâng, tôi đồng ý", "đúng", "vimqa")["boolean_mapped_em"], 0)
        self.assertEqual(answer_metrics("Vâng", "Vâng", "vimqa")["boolean_mapped_em"], 1)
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

    def test_vixstory_prefix_and_empty_retrieved_gold(self):
        questions, corpus, gold, distractor = vixstory_fixture()
        ranking = [([(distractor, 1.0)], 0.2)]
        self.assertEqual(document_prefix("CTX-B-CDEF-GEN22-A1"), "CTX-B-CDEF")
        files = vixstory_inputs(questions, gold, corpus, ranking, retrieved_gold=True)
        self.assertEqual(files["retrieved_gold_inputs.jsonl"][0]["paragraphs"], [])
        self.assertEqual(files["full_gold_inputs.jsonl"][0]["paragraphs"][0]["title"], "[Trường B | Quy định]")
        self.assertEqual(files["pool_sidecar.jsonl"][0]["passages"][0]["passage_id"], distractor)
        self.assertEqual(retrieval_summary(questions, gold, ranking, 1),
                         {"n": 1, "recall_at_k": 0.0, "all_support_in_pool": 0.0, "no_gold_in_pool": 1.0})

    def test_retrieval_rankings_are_ordered_and_ties_use_passage_ids(self):
        questions, corpus, _, _ = vixstory_fixture()
        embedding = config_from_dict({"embedding": {"backend": "mock", "mock_representations": {
            **{row["text"]: {"dense": [1, 0]} for row in corpus.values()},
            questions[0][1]: {"dense": [1, 0]},
        }}}).embedding
        for method in ("bm25", "hybrid"):
            with self.subTest(method=method):
                ranks, _ = rank_corpus(questions, corpus, method, 2, embedding)
                self.assertEqual([pid for pid, _ in ranks[0][0]], sorted(corpus)[:2])

    def test_retriever_identity_ignores_runtime_settings(self):
        path = ROOT / "configs/itercomp_vixstory.yaml"
        first = load_config(path).embedding
        second = load_config(path, {"embedding": {"device": "cuda:1", "cache_dir": "/tmp/cache",
                                                   "local_files_only": True, "mock_representations": {"unused": {}}}}).embedding
        self.assertEqual(settings("hybrid", first), settings("hybrid", second))
        second.revision = "different-revision"
        self.assertNotEqual(settings("hybrid", first), settings("hybrid", second))

    def test_vietnamese_prompts_resolve_from_another_working_directory(self):
        configs = ROOT / "configs"
        with TemporaryDirectory() as cwd:
            previous = Path.cwd()
            try:
                os.chdir(cwd)
                prompts = load_prompts(load_config(configs / "itercomp_vixstory_vi_prompt.yaml"))
            finally:
                os.chdir(previous)
        self.assertIn("return the exact literal string INSUFFICIENT_INFORMATION.", prompts["reader"])
        self.assertIn("Write follow_up_question in the same language", prompts["controller"])
        self.assertTrue(all(chr(96) not in prompt for prompt in prompts.values()))

    def test_qwen_vietnamese_prompt_has_a_distinct_track(self):
        chosen = load_config(ROOT / "configs/itercomp_vi_qwen_ablation_vi_prompt.yaml")
        hashes = prompt_hashes(load_prompts(chosen))
        contract = artifacts.compression_contract(chosen, "itercomp", hashes)
        identity = {"reader": asdict(chosen.reader), "reader_prompt_sha256": hashes["reader"],
                    "reference_tokenizer": asdict(chosen.reference_tokenizer), "compression_contract": contract}
        self.assertFalse(check_track("vimqa", "qwen-ablation-vi-prompt", identity))
        with self.assertRaisesRegex(ValueError, "Prompt hashes differ"):
            check_track("vimqa", "qwen-ablation", identity)

    def test_frozen_profiles(self):
        original = load_config(ROOT / "configs/itercomp_stall_stop.yaml")
        vimqa = load_config(ROOT / "configs/itercomp_vimqa.yaml")
        vixstory = load_config(ROOT / "configs/itercomp_vixstory.yaml")
        self.assertEqual(load_prompts(vimqa), load_prompts(original))
        self.assertEqual(asdict(vimqa.itercomp), asdict(original.itercomp))
        self.assertEqual(asdict(vixstory.decomposition), asdict(original.decomposition))
        self.assertEqual(vimqa.reader.max_new_tokens, 64)
        self.assertEqual(vixstory.reader.max_new_tokens, 256)
        self.assertEqual(len(vixstory.reader.revision), 40)


class VietnameseEndToEndTests(unittest.TestCase):
    def test_adapted_priority_comparison_requires_diagnostic_mode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second, output = (root / name for name in ("vimqa.json", "vixstory.json", "comparison.json"))
            shared = {"split": "test", "synthetic": False, "cross_benchmark_axes": {}, "pilot_lock_sha256": "locked"}
            first.write_text(json.dumps({**shared, "dataset": "vimqa", "track": "transfer", "subset": None, "n": 1003}))
            second.write_text(json.dumps({**shared, "dataset": "vixstory", "track": "vi-prompt",
                                          "subset": "priority", "n": 600}))
            args = ("compare-benchmarks", "--vimqa-report", str(first), "--vixstory-report", str(second),
                    "--output", str(output))
            primary = subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_vi.py"), *args],
                                     cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(primary.returncode, 0)
            self.assertIn("Use --mode diagnostic", primary.stderr)
            self.evaluate(*args, "--mode", "diagnostic")
            result = json.loads(output.read_text())
            self.assertEqual(result["comparison_scope"], "diagnostic")
            self.assertEqual(result["vixstory"]["track"], "vi-prompt")
            self.assertEqual(result["vixstory"]["subset"], "priority")
            self.assertEqual(result["vixstory"]["official_n"], 1700)

    def run_matrix(self, root, dataset, files, arm_inputs, audit=False):
        bundle = root / "bundle"
        write_bundle(bundle, files, {"audit_ids.json": ["qa-1"]} if audit else {},
                     {"dataset": dataset, "split": "test" if audit else "validation", "count": 1},
                     oracle_gold=dataset == "vimqa")
        sample = load_inputs(bundle / "inputs.jsonl")[0]
        config = config_from_dict({"embedding": {"backend": "mock", "device": "cpu", "dtype": "float32"},
                                   "controller": {"backend": "mock", "device": "cpu", "mock_responses": [
                                       '{"answer":"unanswerable","follow_up_question":"What is the answer?"}']},
                                   "itercomp": {"stall_policy": "stop"},
                                   "reader": {"backend": "mock", "device": "cpu", "mock_responses": ["Vâng"]}})
        segments = SentenceDecomposer(config.decomposition).decompose(sample.paragraphs)
        config.embedding.mock_representations = {
            text: {"dense": [1, 0]} for text in [sample.question, "What is the answer?", *(s.text for s in segments)]}
        paths = {}
        for arm, (method, name) in arm_inputs.items():
            gold_path = bundle / "gold.jsonl" if method == "oracle" else None
            inputs = bundle / name
            artifact = run_compression(config, inputs, root / arm / "compress", method, gold_path, resume=True)
            run_compression(config, inputs, root / arm / "compress", method, gold_path, resume=True)
            paths[arm] = run_reader(config, inputs, artifact, root / arm / "read", resume=True)
        matrix = ["--bundle", str(bundle)]
        for arm, path in paths.items():
            matrix.extend((f"--{arm.replace('_', '-')}", str(path)))
        self.evaluate("score", *matrix, "--output", str(root / "metrics"), "--bootstrap-reps", "200")
        if audit:
            self.audit_round_trip(root, matrix)
        return json.loads((root / "metrics/report.json").read_text())

    def evaluate(self, *args):
        command = [sys.executable, str(ROOT / "scripts/evaluate_vi.py"), *args]
        outcome = subprocess.run(command, check=False, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(outcome.returncode, 0, outcome.stderr)

    def audit_round_trip(self, root, matrix):
        audit = root / "audit"
        self.evaluate("audit-export", *matrix, "--output", str(audit))
        packet = list(read_jsonl(audit / "blinded.jsonl"))
        self.assertEqual(len(packet), 4)
        self.assertTrue(all("arm" not in case and "id" not in case for case in packet))
        write_jsonl(audit / "ratings.jsonl", [{**case, "overall_correct": False} for case in packet])
        self.evaluate("audit-aggregate", "--key", str(audit / "private_key.json"), "--ratings",
                      str(audit / "ratings.jsonl"), "--output", str(audit / "summary.json"))
        summary = json.loads((audit / "summary.json").read_text())
        self.assertEqual(summary["baseline_minus_raw_correctness"], {"delta": 0.0, "paired_ci95": [0.0, 0.0]})

    def test_vimqa_paired_staged_run_with_stall_trace(self):
        sample, gold, offsets = vimqa_fixture()
        with TemporaryDirectory() as directory:
            report = self.run_matrix(Path(directory), "vimqa", {"inputs.jsonl": [sample], "gold.jsonl": [gold],
                                                                "sentence_map.jsonl": [offsets]},
                                     {"raw": ("raw", "inputs.jsonl"), "baseline": ("itercomp", "inputs.jsonl"),
                                      "oracle": ("oracle", "inputs.jsonl")})
        baseline = report["arms"]["baseline"]
        self.assertEqual(baseline["sentence_recall"], 1.0)
        self.assertEqual(baseline["replay_dense_only_support_recall"], 1.0)
        self.assertEqual(baseline["no_progress_rate"], 1.0)
        self.assertEqual(baseline["english_followup_rate"], 1.0)
        self.assertEqual(baseline["boolean_mapped_em"], 1.0)
        self.assertEqual(report["success_criterion"]["decision"], "diagnostic_only")

    def test_vixstory_full_gold_and_empty_context_run(self):
        questions, corpus, gold, distractor = vixstory_fixture()
        files = vixstory_inputs(questions, gold, corpus, [([(distractor, 1.0)], 0.2)], retrieved_gold=True)
        with TemporaryDirectory() as directory:
            report = self.run_matrix(Path(directory), "vixstory", files, {
                "raw": ("raw", "inputs.jsonl"), "baseline": ("itercomp", "inputs.jsonl"),
                "oracle": ("raw", "full_gold_inputs.jsonl"), "retrieved_gold": ("raw", "retrieved_gold_inputs.jsonl"),
            }, audit=True)
        self.assertEqual(report["oracle_arm"], "Full Gold Oracle")
        self.assertEqual(report["arms"]["baseline"]["conditional_support_retention_n"], 0)
        self.assertEqual(report["arms"]["baseline"]["no_gold_in_pool"], 1.0)
        self.assertEqual(report["arms"]["oracle"]["overall_passage_recall"], 1.0)
        self.assertEqual(report["arms"]["retrieved_gold"]["pooled_context_retention"], 0.0)
