"""CPU tests for the Vietnamese v2 pipeline upgrades (qwen-vi-v2) and telemetry fixes."""
import ast
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import yaml

from itercomp import artifacts
from itercomp.backends.base import LLMBackend
from itercomp.config import compression_settings, config_from_dict, load_config
from itercomp.decomposition import SentenceDecomposer, vi_sentence_spans
from itercomp.experiment import run_compression, run_reader
from itercomp.pipeline import CompressionPipeline, ReaderPipeline
from itercomp.prompt_builder import load_prompts, prompt_hashes, render_segments
from itercomp.schemas import EvidenceSegment, InputSample, Paragraph
from scripts.evaluate_vi import check_track, track_config_path
from tests.test_core import ROOT, compression, config, sample
from tests.test_evaluate_vi import vixstory_fixture
from tests.test_stall_policy import STALL_REPLY
from vi_benchmark.data import vixstory_inputs, write_bundle
from vi_benchmark.metrics import abstention_kind, normalize_punct_spaced, score_row


class VietnameseV2PipelineTests(unittest.TestCase):
    def test_vi_sentencizer_preserves_offsets_and_merges_legal_prefixes(self):
        text = (
            "Điều 12. Quy định học bổng tại TP.HCM. "
            "1. Sinh viên đạt điểm 8.5 trở lên hoặc 0,5 tín chỉ tại https://hcmut.edu.vn/vi/hoc-bong. "
            "2. PGS. TS. Nguyễn Văn A hướng dẫn chi tiết."
        )
        spans = vi_sentence_spans(text)
        self.assertGreaterEqual(len(spans), 2)
        prev = 0
        for a, b in spans:
            self.assertGreaterEqual(a, prev)
            self.assertLess(a, b)
            self.assertFalse(text[prev:a].strip())
            self.assertTrue(text[a:b].strip())
            self.assertGreater(b - a, 15)
            prev = b
        self.assertFalse(text[prev:].strip())
        # Ensure "Điều 12." is NOT emitted as a tiny standalone segment
        self.assertTrue(text[spans[0][0]:spans[0][1]].startswith("Điều 12. Quy định"))

        para = Paragraph(0, "[Trường A | Quy định]", text)
        segs = SentenceDecomposer(config_from_dict({"decomposition": {"strategy": "vi_sentencizer", "language": "vi"}}).decomposition).decompose([para])
        self.assertEqual(len(segs), len(spans))
        for seg in segs:
            self.assertEqual(para.paragraph_text[seg.start_char:seg.end_char], seg.text)

    def test_grouped_header_rendering_deduplicates_consecutive_paragraph_titles(self):
        segs = [
            EvidenceSegment("p0_s0", 0, 0, "Câu một.", "[Trường A | Quy chế]"),
            EvidenceSegment("p0_s1", 0, 1, "Câu hai.", "[Trường A | Quy chế]"),
            EvidenceSegment("p1_s0", 1, 0, "Câu ba.", "[Trường B | Học phí]"),
        ]
        legacy = config_from_dict({"context": {"include_titles": True, "group_titles_by_paragraph": False}}).context
        grouped = config_from_dict({"context": {"include_titles": True, "group_titles_by_paragraph": True}}).context
        self.assertEqual(
            render_segments(segs, legacy),
            "[Trường A | Quy chế]: Câu một.\n[Trường A | Quy chế]: Câu hai.\n[Trường B | Học phí]: Câu ba.",
        )
        self.assertEqual(
            render_segments(segs, grouped),
            "[Trường A | Quy chế]: Câu một. Câu hai.\n[Trường B | Học phí]: Câu ba.",
        )

    def test_max_explore_passes_bounds_stall_exploration(self):
        c = config()
        c.itercomp.stall_policy = "explore"
        c.itercomp.explore_top_m = 1
        c.itercomp.max_explore_passes = 1
        pipeline, _, backend = compression(c, [STALL_REPLY] * 5)
        result = pipeline.compress(sample())
        self.assertEqual(result["explore_passes"], 1)
        self.assertEqual(result["stop_reason"], "no_progress")
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(len(backend.messages), 2)
        self.assertTrue(result["stall"]["explore_budget_exhausted"])
        self.assertEqual(result["selected_evidence_ids"], ["p3_s0", "p7_s0"])

    def test_neighbor_window_expands_within_same_paragraph_only(self):
        s0 = "Câu đầu tiên của đoạn thứ nhất."
        s1 = "Câu quan trọng nằm ở chính giữa."
        s2 = "Câu cuối cùng của đoạn thứ nhất."
        s3 = "Đoạn thứ hai hoàn toàn khác biệt."
        para0 = Paragraph(0, "T0", f"{s0} {s1} {s2}")
        para1 = Paragraph(1, "T1", s3)
        inp = InputSample("win-1", "Hỏi câu giữa?", (para0, para1))
        c = config_from_dict({
            "embedding": {
                "backend": "mock", "device": "cpu", "dtype": "float32",
                "mock_representations": {
                    "Hỏi câu giữa?": {"dense": [1.0, 0.0]},
                    s0: {"dense": [0.1, 0.9]},
                    s1: {"dense": [1.0, 0.0]},
                    s2: {"dense": [0.1, 0.9]},
                    s3: {"dense": [0.0, 1.0]},
                },
            },
            "controller": {"backend": "mock", "device": "cpu",
                           "mock_responses": ['{"answer":"answerable","follow_up_question":null}']},
            "reader": {"backend": "mock", "device": "cpu", "mock_responses": ["Đáp án"]},
            "itercomp": {"stall_policy": "stop", "neighbor_window": 1},
            "decomposition": {"strategy": "vi_sentencizer", "language": "vi"},
        })
        prompts = load_prompts(c)
        from itercomp.embedding import create_encoder
        from itercomp.backends import create_backend
        res = CompressionPipeline(c, prompts, create_encoder(c.embedding), create_backend(c.controller)).compress(inp)
        self.assertIsNone(res["error"])
        # Only p0_s1 crossed p90, so window=1 pulls in p0_s0 and p0_s2, but NEVER p1_s0.
        self.assertEqual(res["selected_evidence_ids"], ["p0_s0", "p0_s1", "p0_s2"])
        self.assertEqual(res["predicted_support_idxs"], [0])

    def test_failed_reader_without_call_records_none_tokens_instead_of_zero(self):
        class OverlengthBackend(LLMBackend):
            def count_text(self, text):
                return len(text.split())
            def generate(self, messages):
                raise ValueError("Context limit exceeded: 9000 input + 256 output > 8192")

        pipeline, _, _ = compression()
        artifact = pipeline.compress(sample())
        pred = ReaderPipeline(config(), load_prompts(config()), OverlengthBackend()).read(artifact)
        self.assertEqual(pred["stop_reason"], "error")
        self.assertIsNone(pred["reader_input_tokens"])
        self.assertIsNone(pred["reader_output_tokens"])
        self.assertEqual(pred["reader_llm_calls"], 0)

    def test_qwen_vi_v2_configs_prompts_and_track_contract(self):
        for dataset, expected_cap, expected_grouped, expected_win in (
            ("vimqa", 64, False, 0),
            ("vixstory", 256, True, 1),
        ):
            with self.subTest(dataset=dataset):
                path = track_config_path(dataset, "qwen-vi-v2")
                with TemporaryDirectory() as cwd:
                    prev = Path.cwd()
                    try:
                        os.chdir(cwd)
                        chosen = load_config(path)
                        prompts = load_prompts(chosen)
                    finally:
                        os.chdir(prev)
                self.assertEqual(chosen.reader.max_new_tokens, expected_cap)
                self.assertEqual(chosen.decomposition.strategy, "vi_sentencizer")
                self.assertTrue(chosen.embedding.include_titles)
                self.assertEqual(chosen.context.group_titles_by_paragraph, expected_grouped)
                self.assertEqual(chosen.itercomp.neighbor_window, expected_win)
                self.assertEqual(chosen.itercomp.stall_policy, "explore")
                self.assertEqual(chosen.itercomp.max_explore_passes, 1)
                self.assertTrue(all(chr(96) not in txt for txt in prompts.values()))
                self.assertIn("INSUFFICIENT_INFORMATION", prompts["reader"])

                hashes = prompt_hashes(prompts)
                contract = artifacts.compression_contract(chosen, "itercomp", hashes)
                identity = {
                    "reader": asdict(chosen.reader),
                    "reader_prompt_sha256": hashes["reader"],
                    "reference_tokenizer": asdict(chosen.reference_tokenizer),
                    "compression_contract": contract,
                }
                self.assertFalse(check_track(dataset, "qwen-vi-v2", identity))
                with self.assertRaises(ValueError):
                    check_track(dataset, "qwen-ablation-vi-prompt", identity)

    def test_legacy_compression_settings_omit_new_defaults(self):
        legacy = load_config(ROOT / "configs/itercomp_vimqa.yaml")
        hashes = prompt_hashes(load_prompts(legacy))
        cs = compression_settings(legacy, "itercomp", hashes)
        self.assertNotIn("group_titles_by_paragraph", cs["context"])
        self.assertNotIn("max_explore_passes", cs["itercomp"])
        self.assertNotIn("neighbor_window", cs["itercomp"])

    def test_refusal_zeroed_f1_punct_spaced_and_vixstory_coverage_metrics(self):
        self.assertEqual(normalize_punct_spaced("0,5 điểm (2021-2022) tra/thi"), "0 5 điểm 2021 2022 tra thi")
        gold = {"id": "q1", "answer": "Điểm làm tròn đến 0,5 điểm năm 2021-2022.", "gold_passage_ids": ["P1"]}
        sidecar = {"id": "q1", "retrieval_seconds": 0.1, "passages": [{"idx": 0, "passage_id": "P1"}]}
        raw_pred = {"raw_context_tokens": 100}
        pred = {
            "id": "q1", "predicted_answer": "Không có thông tin về điểm 0,5 năm 2021-2022.",
            "reader_raw_response": "Không có thông tin về điểm 0,5 năm 2021-2022.",
            "predicted_support_idxs": [0], "selected_evidence_ids": ["p0_s0"],
            "segment_catalog": [
                {"id": "p0_s0", "paragraph_idx": 0, "sentence_idx": 0, "text": "A" * 40, "title": "[Trường A | T]"},
                {"id": "p0_s1", "paragraph_idx": 0, "sentence_idx": 1, "text": "B" * 60, "title": "[Trường A | T]"},
            ],
            "compressed_context": "[Trường A | T]: " + ("A" * 40),
            "stop_reason": "answerable", "iterations": 1, "controller_calls": [],
            "iteration_trace": [], "raw_context_tokens": 100, "compressed_context_tokens": 50,
            "controller_input_tokens": 10, "controller_output_tokens": 5,
            "reader_input_tokens": 20, "reader_output_tokens": 10,
        }
        row = score_row("vixstory", "baseline", pred, raw_pred, gold, sidecar, 384,
                        {"semantic_weight": 0.6, "percentile": 90},
                        ("raw_context_tokens", "compressed_context_tokens"))
        self.assertTrue(row["abstained"])
        self.assertGreater(row["answer_f1"], 0.0)       # Legacy lexical F1 preserved
        self.assertEqual(row["refusal_zeroed_f1"], 0.0)  # Diagnostic refusal-zeroed F1 is 0
        self.assertAlmostEqual(row["gold_passage_char_coverage"], 0.4, places=4)
        self.assertAlmostEqual(row["header_char_share"], 16 / 56, places=4)

    def test_vietnamese_refusal_prefixes_catch_qwen_preambles_without_false_positives(self):
        for text in (
            "Thông tin không cung cấp số lượng giảng viên.\nINSUFFICIENT_INFORMATION",
            "Thông tin không đề cập đến quy định này.",
            "Thông tin được cung cấp không có chi tiết về học phí.",
            "Tài liệu không cung cấp dữ kiện về trường này.",
            "Ngữ cảnh không đề cập đến học bổng.",
            "Không có dữ kiện để trả lời câu hỏi.",
        ):
            with self.subTest(text=text):
                self.assertEqual(abstention_kind(text), "refusal_phrase")
        # Partial answer that answers part 1 and flags part 2 must stay "answered"
        partial = (
            "Không tính điểm ưu tiên. Thông tin không đề cập đến cách tính điểm xét tuyển "
            "cao nhất của Trường Đại học Bách khoa. INSUFFICIENT_INFORMATION"
        )
        self.assertEqual(abstention_kind(partial), "answered")

    def test_cli_new_overrides_reach_resolved_config(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "cli"
            subprocess.run([
                sys.executable, str(ROOT / "scripts/run_experiment.py"), "--stage", "compress",
                "--config", str(ROOT / "configs/mock_synthetic.yaml"),
                "--inputs", str(ROOT / "tests/fixtures/inputs.jsonl"),
                "--include-embedding-titles", "--include-context-titles", "--group-context-titles",
                "--decomposition-strategy", "vi_sentencizer",
                "--stall-policy", "explore", "--max-explore-passes", "1",
                "--neighbor-window", "1", "--max-iterations", "3",
                "--output-dir", str(out),
            ], check=True, capture_output=True, cwd=ROOT)
            resolved = yaml.safe_load((out / "resolved_config.yaml").read_text(encoding="utf-8"))
            self.assertTrue(resolved["embedding"]["include_titles"])
            self.assertTrue(resolved["context"]["include_titles"])
            self.assertTrue(resolved["context"]["group_titles_by_paragraph"])
            self.assertEqual(resolved["decomposition"]["strategy"], "vi_sentencizer")
            self.assertEqual(resolved["itercomp"]["max_explore_passes"], 1)
            self.assertEqual(resolved["itercomp"]["neighbor_window"], 1)
            self.assertEqual(resolved["itercomp"]["max_iterations"], 3)

    def test_kaggle_v2_notebook_valid_json_and_python_syntax(self):
        nb_path = ROOT / "notebooks/run_vi_qwen_v2_kaggle.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(nb["cells"]), 10)
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                lines = [ln if not ln.lstrip().startswith("!") else "pass" for ln in src.splitlines()]
                ast.parse("\n".join(lines))


if __name__ == "__main__":
    unittest.main()
