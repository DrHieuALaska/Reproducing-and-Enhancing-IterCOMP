"""Offline tests for the VIMQA baselines and custom IterCOMP profiles."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.run_vimqa import BASELINES, ROOT, profile, report_runs, run_job, run_version
from itercomp.config import load_config
from itercomp.dataset import input_sample, read_jsonl
from itercomp.decomposition import SentenceDecomposer
from itercomp.prompt_builder import load_prompts, prompt_hashes
from itercomp.serialization import file_hash
from vi_benchmark import data, metrics


class VimqaTests(unittest.TestCase):
    def test_questions_and_evidence_are_separate(self):
        record = {
            "id": "q", "question": "Thủ đô?", "answer": "Hà Nội",
            "context": {"title": [str(i) for i in range(10)], "sentences": [["Hà Nội.", "Thủ đô."]] * 10},
            "supporting_facts": {"title": ["0"], "sent_id": [1]},
        }
        sample, gold = data.convert(record)
        self.assertEqual(input_sample(sample).paragraphs[0].paragraph_text, "Hà Nội. Thủ đô.")
        self.assertEqual(gold["support"], {(0, 1)})
        catalog = [
            {"id": "a", "paragraph_idx": 0, "start_char": 0, "end_char": 11},
            {"id": "b", "paragraph_idx": 0, "start_char": 12, "end_char": 15},
        ]
        alignment = metrics.SentenceAlignment(gold, catalog)
        self.assertEqual(alignment.recover(["a"]), {(0, 0)})
        self.assertEqual(alignment.recover(["a", "b"]), {(0, 0), (0, 1)})

    def test_custom_spans_and_unchanged_default(self):
        default = load_config(ROOT / "configs/itercomp_original.yaml").decomposition
        self.assertEqual((default.strategy, default.language), ("spacy_sentencizer", "en"))
        text = "  TP. Hồ Chí Minh là một thành phố. Đây là câu thứ hai.  "
        sample = input_sample({"id": "q", "question": "Ở đâu?", "paragraphs": [
            {"idx": 2, "title": "T", "paragraph_text": text}]})
        for version in ("v1", "v4"):
            cfg = profile(version)
            self.assertEqual((cfg.decomposition.strategy, cfg.decomposition.language), ("vi_sentencizer", "vi"))
            segments = SentenceDecomposer(cfg.decomposition).decompose(sample.paragraphs)
            self.assertEqual([s.id for s in segments], ["p2_s0", "p2_s1"])
            self.assertEqual([s.text for s in segments], ["TP. Hồ Chí Minh là một thành phố.", "Đây là câu thứ hai."])
            for segment in segments:
                self.assertEqual(segment.text, text[segment.start_char:segment.end_char])
            cfg.decomposition.language = "en"
            with self.assertRaisesRegex(ValueError, "requires language vi"):
                cfg.validate()

    def test_whole_paragraph_baselines(self):
        sample, gold = data.convert({
            "id": "q", "question": "Thủ đô?", "answer": "Hà Nội",
            "context": {"title": [str(i) for i in range(10)], "sentences": [[f"Câu {i}."] for i in range(10)]},
            "supporting_facts": {"title": ["5", "0"], "sent_id": [0, 0]},
        })
        with TemporaryDirectory() as tmp:
            inputs = Path(tmp) / "inputs.jsonl"
            inputs.write_text(json.dumps(sample) + "\n", encoding="utf-8")
            configs = {name: profile(name) for name in BASELINES}
            for cfg in configs.values():
                cfg.reader.backend = "mock"
                cfg.reader.mock_responses = ["Hà Nội"]
            dirs = run_job(configs, inputs, {"q": gold}, Path(tmp), 2)
            flagged, = read_jsonl(inputs.with_name("oracle_support.jsonl"))
            self.assertEqual(set(flagged), {"id", "question", "paragraphs"})
            self.assertEqual([p["idx"] for p in flagged["paragraphs"] if p["is_supporting"]], [0, 5])
            self.assertNotIn("is_supporting", inputs.read_text())
            with patch.object(data, "INPUT_SHA256", file_hash(inputs)):
                report = report_runs(dirs, configs, {"q": gold})
                self.assertEqual(set(report["models"]), {"reader"})
                for arm in report["arms"].values():
                    self.assertIsNone(arm["segmentation"])
                    self.assertEqual(arm["sentence_recall"], 1)
                    self.assertEqual(arm["answer_f1"], 1)

    def test_normalization_and_unusable_answers(self):
        self.assertEqual(metrics.normalize("“ĐU\u0301NG” — Việt Nam…"), "đúng việt nam")
        self.assertNotEqual(metrics.normalize("ma"), metrics.normalize("má"))
        self.assertAlmostEqual(metrics.token_f1("hà nội", "ở hà nội"), 0.8)
        row = dict(predicted_answer="đúng", predicted_support_idxs=[], selected_evidence_ids=[],
                   segment_catalog=[], stop_reason="answerable", raw_context_tokens=10,
                   compressed_context_tokens=2, reader_output_tokens=1, iterations=1, total_seconds=1)
        gold = dict(answer="đúng", paragraphs=[], sentences=[], support={(0, 0)})
        self.assertEqual(metrics.score(row, gold)["answer_em"], 1)
        for update in (dict(error={"type": "ValueError"}), dict(reader_abstained=True),
                       dict(reader_parse_status="truncated"), dict(reader_parse_status="invalid_answer_line"),
                       dict(predicted_answer="INSUFFICIENT_INFORMATION")):
            result = metrics.score({**row, **update}, gold)
            self.assertEqual((result["answer_em"], result["answer_f1"]), (0, 0))

    def test_paired_delta_direction_and_length(self):
        a = [{"answer_em": 0, "answer_f1": 0.5}]
        b = [{"answer_em": 1, "answer_f1": 1}]
        self.assertEqual(metrics.compare(a, b, reps=10)["answer_f1"]["paired_ci95"], [0.5, 0.5])
        with self.assertRaises(ValueError):
            metrics.compare(a, b * 2, reps=10)

    def test_both_stages_and_reader_identity(self):
        sample, gold = data.convert({
            "id": "q", "question": "Thủ đô?", "answer": "Hà Nội",
            "context": {"title": [str(i) for i in range(10)], "sentences": [["Hà Nội."]] * 10},
            "supporting_facts": {"title": ["0"], "sent_id": [0]},
        })
        with TemporaryDirectory() as tmp:
            inputs = Path(tmp) / "inputs.jsonl"
            labels = {"q2": gold, "q1": gold, "q3": gold}
            inputs.write_text("".join(json.dumps(dict(sample, id=rid)) + "\n" for rid in labels), encoding="utf-8")
            dirs = {v: Path(tmp) / v for v in ("v1", "v4")}
            configs = {v: profile(v) for v in dirs}
            for v, cfg in configs.items():
                cfg.embedding.backend = cfg.controller.backend = cfg.reader.backend = "mock"
                texts = ["Thủ đô?", "Hà Nội."] + [f"{i}: Hà Nội." for i in range(10)]
                cfg.embedding.mock_representations = {text: {"dense": [1.0]} for text in texts}
                cfg.controller.mock_responses = ['{"answer":"answerable","follow_up_question":null}']
                cfg.reader.mock_responses = ["Hà Nội" if v == "v1" else "Hà Nội [p0_s0]\nANSWER: Hà Nội"]
                if v == "v1":
                    run_version(v, cfg, inputs, dirs[v], 0)
                else:
                    dirs.update(run_job({v: cfg}, inputs, labels, Path(tmp), 2))
                    self.assertEqual([r["id"] for r in read_jsonl(dirs[v] / "predictions.jsonl")], list(labels))
            with patch.object(data, "INPUT_SHA256", file_hash(inputs)):
                report = report_runs(dirs, configs, labels)
                for arm in report["arms"].values():
                    self.assertEqual(arm["answer_f1"], 1)
                with self.assertRaisesRegex(ValueError, "configuration"):
                    report_runs({"v1": dirs["v4"], "v4": dirs["v1"]}, configs, labels)

    def test_reference_profiles(self):
        report = json.loads((ROOT / "analysis/vimqa/vimqa_test1003_v1_v4.json").read_text(encoding="utf-8"))
        self.assertEqual(set(report["arms"]), {"raw", "oracle", "v1", "v4"})
        self.assertEqual(report["inputs_sha256"], data.INPUT_SHA256)
        self.assertEqual(report["n"], data.COUNT)
        for version, arm in report["arms"].items():
            config = profile(version)
            hashes = prompt_hashes(load_prompts(config))
            if version in BASELINES:
                self.assertEqual(arm["prompt_sha256"], {"reader": hashes["reader"]})
                self.assertIsNone(arm["segmentation"])
                self.assertEqual(arm["n"], data.COUNT)
                continue
            self.assertEqual(arm["segmentation"], config.decomposition.strategy)
            self.assertEqual(arm["prompt_sha256"], hashes)
            self.assertEqual(config.itercomp.stall_policy, "stop" if version == "v4" else "none")
            self.assertEqual(config.embedding.include_titles, version == "v4")
            self.assertEqual(config.context.include_titles, version == "v4")
            self.assertEqual(config.reader.max_new_tokens, 384 if version == "v4" else 64)
            self.assertEqual(config.prompts.reader_format, arm["reader_format"])
            for role, model in report["models"].items():
                self.assertEqual({k: getattr(getattr(config, role), k) for k in model}, model)
            self.assertEqual(sum(arm["outcomes"].values()), data.COUNT)
            self.assertEqual(arm["n"], data.COUNT)
        for key, stats in report["v4_minus_v1"].items():
            self.assertAlmostEqual(stats["delta"], report["arms"]["v4"][key] - report["arms"]["v1"][key])
            self.assertEqual(stats["improved"] + stats["worsened"] + stats["tied"], data.COUNT)
