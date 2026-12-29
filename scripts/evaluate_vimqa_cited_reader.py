"""Score paired VIMQA V1 and V4 Kaggle exports against local labels."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from itercomp.dataset import read_jsonl
from itercomp.serialization import file_hash
from vi_benchmark.data import SEED, bundle_indices, verify_manifest
from vi_benchmark.metrics import (
    SentenceAlignment, abstention_kind, answer_metrics, language, mean,
    normalize_punct_spaced, paired_compare, token_f1,
)

SPLIT_DEFAULTS = {
    "pilot60": {
        "bundle": ROOT / "data/raw/vi/vimqa/validation",
        "subset": "pilot",
        "bootstrap_reps": 2000,
    },
    "test1003": {
        "bundle": ROOT / "data/raw/vi/vimqa/test",
        "subset": None,
        "bootstrap_reps": 10000,
    },
}

DISPLAY_ORDER = (
    "orig_en_llama", "orig_en_qwen", "orig_vi_llama", "orig_vi_qwen",
    "v4_vi_llama", "v4_vi_qwen", "cited_reader_vi_llama",
)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def index_predictions(path, expected_ids):
    rows = {}
    for row in read_jsonl(path):
        rid = row["id"]
        if rid in rows:
            raise ValueError(f"Duplicate prediction ID {rid} in {path}")
        rows[rid] = row
    missing = set(expected_ids) - rows.keys()
    extra = rows.keys() - set(expected_ids)
    if missing or extra:
        raise ValueError(f"{path} has {len(missing)} missing and {len(extra)} unexpected prediction IDs")
    return {rid: rows[rid] for rid in expected_ids}


def prediction_source(path, manifest):
    checksum = file_hash(path)
    source = {"predictions_sha256": checksum}
    metadata = path.with_name("run_metadata.json")
    if metadata.is_file():
        run = load_json(metadata)
        identity = run["identity"]
        if run["output_sha256"] != checksum or identity["dataset_sha256"] != manifest["sha256"]["inputs.jsonl"]:
            raise ValueError(f"Prediction or input checksum differs from run metadata for {path}")
        contract = identity["compression_contract"]
        settings = contract["settings"]
        source.update(
            algorithm_source_sha256=contract["algorithm_source_sha256"],
            reader_source_sha256=identity["reader_source_sha256"],
            controller_prompt_sha256=settings["controller_prompt_sha256"],
            reader_prompt_sha256=identity["reader_prompt_sha256"],
            stall_policy=settings["itercomp"]["stall_policy"],
            titles_in_retrieval=settings["embedding"]["include_titles"],
            titles_in_context=settings["context"]["include_titles"],
            reader_max_new_tokens=identity["reader"]["max_new_tokens"],
        )
        for name, model in (("embedding", settings["embedding"]), ("controller", settings["controller"]),
                            ("reader", identity["reader"])):
            source[name] = {key: model[key] for key in ("model_id", "revision")}
    return source


def unpack_bundle(bundle_src, temp_dirs):
    bundle_src = bundle_src.resolve()
    if bundle_src.is_file() and bundle_src.suffix == ".zip":
        td = TemporaryDirectory(prefix="vimqa-cited-eval-")
        temp_dirs.append(td)
        extract_root = Path(td.name)
        with ZipFile(bundle_src) as zf:
            zf.extractall(extract_root)
        return extract_root
    if bundle_src.is_dir():
        return bundle_src
    raise FileNotFoundError(f"Invalid bundle path: {bundle_src}")


def classify_abstention(prediction):
    raw = prediction.get("reader_raw_response")
    if raw is None:
        return None, False
    is_cited = "reader_parse_status" in prediction or "reader_abstained" in prediction
    if not is_cited:
        kind = abstention_kind(raw)
        refused = kind in ("exact_sentinel", "sentinel_variant", "refusal_phrase", "empty_output")
        return kind, refused
    if prediction.get("reader_abstained"):
        return "cited_explicit_abstention", True
    status = prediction.get("reader_parse_status")
    if status == "truncated":
        return "cited_truncated_no_answer", True
    if status == "invalid_answer_line":
        return "cited_invalid_answer_line", True
    answer = prediction.get("predicted_answer") or ""
    if not answer.strip():
        return "empty_output", True
    ans_kind = abstention_kind(answer)
    if ans_kind in ("exact_sentinel", "sentinel_variant", "refusal_phrase", "empty_output"):
        return ans_kind, True
    return "answered", False


def score_vimqa_row(arm_name, prediction, gold, sidecar):
    failure = bool(prediction.get("error"))
    abst_kind, refused = classify_abstention(prediction)
    answer = "" if (failure or refused) else (prediction.get("predicted_answer") or "")
    scores = answer_metrics(answer, gold["answer"])
    punct_f1 = 0.0 if (failure or refused) else token_f1(
        normalize_punct_spaced(answer), normalize_punct_spaced(gold["answer"])
    )

    iterative = prediction.get("method") == "itercomp"
    selected_paras = set(prediction.get("predicted_support_idxs") or [])
    gold_paras = {p["idx"] for p in gold["paragraphs"] if p["is_supporting"]}
    para_recall = len(selected_paras & gold_paras) / len(gold_paras) if gold_paras else 0.0
    all_paras = gold_paras <= selected_paras

    gold_sents = {tuple(pair) for pair in gold["supporting_sentences"]}
    alignment = SentenceAlignment(gold, sidecar, prediction.get("segment_catalog") or [])
    kept_sents = alignment.recover(prediction.get("selected_evidence_ids") if iterative else None, selected_paras)
    sent_recall = len(kept_sents & gold_sents) / len(gold_sents) if gold_sents else 0.0
    sent_prec = len(kept_sents & gold_sents) / len(kept_sents) if kept_sents else 0.0
    all_sents = gold_sents <= kept_sents

    # Prefer Llama-3 reference tokenizer counts when present (e.g. Qwen3-4B arms)
    raw_tok = prediction.get("reference_raw_context_tokens")
    if raw_tok is None:
        raw_tok = prediction.get("raw_context_tokens")
    comp_tok = prediction.get("reference_compressed_context_tokens")
    if comp_tok is None:
        comp_tok = prediction.get("compressed_context_tokens")

    gen_tokens = [
        prediction.get(f"{stage}_{kind}_tokens")
        for stage in ("controller", "reader") for kind in ("input", "output")
    ]
    total_llm_tokens = sum(gen_tokens) if None not in gen_tokens else None

    trace = prediction.get("iteration_trace") or []
    followups = [language(step["follow_up_question"]) for step in trace if step.get("follow_up_question")]
    calls = prediction.get("controller_calls") or []
    parse_errors = sum(bool(c.get("parse_error")) for c in calls)
    is_cited = "reader_parse_status" in prediction or "reader_abstained" in prediction

    ans_lang = language(answer) if answer and not refused else None
    non_bool_en_ans = (not gold["canonical_boolean"]) and (not refused) and (ans_lang == "english")

    return {
        "id": gold["id"],
        "arm": arm_name,
        **scores,
        "punct_spaced_f1": punct_f1,
        "error": failure,
        "abstention": abst_kind,
        "abstained": refused,
        "paragraph_recall": para_recall,
        "all_support_paragraphs": all_paras,
        "sentence_recall": sent_recall,
        "sentence_precision": sent_prec,
        "all_support_sentences": all_sents,
        "raw_context_tokens": raw_tok,
        "compressed_context_tokens": comp_tok,
        "context_retention": (comp_tok / raw_tok) if (raw_tok and comp_tok is not None) else None,
        "total_llm_tokens": total_llm_tokens,
        "controller_input_tokens": gen_tokens[0],
        "controller_output_tokens": gen_tokens[1],
        "reader_input_tokens": gen_tokens[2],
        "reader_output_tokens": gen_tokens[3],
        "iterations": prediction.get("iterations"),
        "stop_reason": prediction.get("stop_reason"),
        "no_progress": prediction.get("stop_reason") == "no_progress",
        "controller_parse_error": bool(parse_errors),
        "followup_languages": followups,
        "compression_seconds": prediction.get("compression_seconds"),
        "reader_seconds": prediction.get("reader_seconds"),
        "total_seconds": prediction.get("total_seconds"),
        "reader_language": ans_lang,
        "non_bool_english_answer": non_bool_en_ans,
        "is_cited": is_cited,
        "reader_parse_status": prediction.get("reader_parse_status"),
        "reader_output_truncated": bool(prediction.get("reader_output_truncated")) if is_cited else False,
        "unknown_citations": bool(prediction.get("reader_unknown_citation_ids")) if is_cited else False,
        "cited_facts_count": len(prediction.get("reader_cited_facts") or []) if is_cited else None,
        "missing_links_count": len(prediction.get("reader_missing_links") or []) if is_cited else None,
        "canonical_boolean": gold["canonical_boolean"],
        "labeled_paragraphs": gold["labeled_paragraphs"],
        "length_band": gold["length_band"],
        "predicted_answer": answer,
        "raw_predicted_answer": prediction.get("predicted_answer") or "",
        "reader_raw_response": prediction.get("reader_raw_response") or "",
    }


def summarize_arm(rows):
    n = len(rows)
    out = {"n": n}
    for key in (
        "answer_f1", "answer_em", "boolean_mapped_f1", "boolean_mapped_em", "punct_spaced_f1",
        "abstained", "error", "paragraph_recall", "all_support_paragraphs",
        "sentence_recall", "sentence_precision", "all_support_sentences",
        "context_retention", "total_llm_tokens", "reader_input_tokens", "reader_output_tokens",
        "iterations", "no_progress", "controller_parse_error",
        "compression_seconds", "reader_seconds", "total_seconds",
    ):
        out[key] = mean([r[key] for r in rows])

    paired_tok = [r for r in rows if r["raw_context_tokens"] and r["compressed_context_tokens"] is not None]
    if paired_tok:
        numer = sum(r["compressed_context_tokens"] for r in paired_tok)
        denom = sum(r["raw_context_tokens"] for r in paired_tok)
        out["pooled_context_retention"] = numer / denom if denom else None
    else:
        out["pooled_context_retention"] = None

    followups = Counter(lang for r in rows for lang in r["followup_languages"])
    out["english_followup_rate"] = followups["english"] / sum(followups.values()) if followups else None
    out["abstention_counts"] = dict(Counter(r["abstention"] or "none" for r in rows))
    out["stop_reasons"] = dict(Counter(r["stop_reason"] for r in rows))
    out["reader_language_counts"] = dict(Counter(r["reader_language"] for r in rows if r["reader_language"]))

    non_bool_answered = [r for r in rows if not r["canonical_boolean"] and not r["abstained"]]
    out["non_bool_english_answer_rate"] = (
        fmean(r["non_bool_english_answer"] for r in non_bool_answered) if non_bool_answered else None
    )

    if any(r["is_cited"] for r in rows):
        out["cited_parse_status_counts"] = dict(Counter(r["reader_parse_status"] for r in rows))
        out["cited_invalid_answer_line_rate"] = fmean(r["reader_parse_status"] == "invalid_answer_line" for r in rows)
        out["cited_truncated_rate"] = fmean(r["reader_output_truncated"] for r in rows)
        out["cited_unknown_citations_rate"] = fmean(r["unknown_citations"] for r in rows)
        out["mean_cited_facts_count"] = mean([r["cited_facts_count"] for r in rows])
        out["mean_missing_links_count"] = mean([r["missing_links_count"] for r in rows])
    return out


def pct(value):
    return f"{100 * value:.2f}%" if value is not None else "—"


def delta_pp(entry):
    if entry is None:
        return "—"
    d = 100 * entry["delta"]
    lo, hi = (100 * x for x in entry["paired_ci95"])
    return f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def ordered_arm_names(arms):
    known = [k for k in DISPLAY_ORDER if k in arms]
    extra = [k for k in arms if k not in DISPLAY_ORDER]
    return known + extra


def print_summary_table(report):
    arms = report["arms"]
    order = ordered_arm_names(arms)
    print(f"\n=== VIMQA ({report['split']}, n={report['n']}) — IterCOMP V1 and V4 ===")
    print("| Arm | Ans F1 | Ans EM | BoolF1 | BoolEM | Abst | SentRec | Ret% | ReadTok | Read(s) | Total(s) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in order:
        a = arms[name]
        rtok = f"{a['reader_output_tokens']:.1f}" if a["reader_output_tokens"] is not None else "—"
        rsec = f"{a['reader_seconds']:.2f}" if a["reader_seconds"] is not None else "—"
        tsec = f"{a['total_seconds']:.2f}" if a["total_seconds"] is not None else "—"
        print(
            f"| `{name}` | {pct(a['answer_f1'])} | {pct(a['answer_em'])} | "
            f"{pct(a['boolean_mapped_f1'])} | {pct(a['boolean_mapped_em'])} | "
            f"{pct(a['abstained'])} | {pct(a['sentence_recall'])} | "
            f"{pct(a['pooled_context_retention'])} | {rtok} | {rsec} | {tsec} |"
        )

    cited_arms = [k for k in order if "cited_parse_status_counts" in arms[k]]
    if cited_arms:
        print("\n=== Cited Reader Diagnostics ===")
        for name in cited_arms:
            c = arms[name]
            print(
                f"- `{name}`: parse={c.get('cited_parse_status_counts')} | "
                f"invalid={pct(c.get('cited_invalid_answer_line_rate'))} | "
                f"trunc={pct(c.get('cited_truncated_rate'))} | "
                f"unk_cit={pct(c.get('cited_unknown_citations_rate'))} | "
                f"facts={c.get('mean_cited_facts_count'):.2f} | "
                f"non_bool_en={pct(c.get('non_bool_english_answer_rate'))}"
            )

    print("\n=== Key Paired Deltas (pp, 95% paired bootstrap CI) ===")
    for pair_name, metrics in report["comparisons"].items():
        print(
            f"- `{pair_name}`: Ans F1 {delta_pp(metrics['answer_f1'])} | "
            f"BoolF1 {delta_pp(metrics['boolean_mapped_f1'])} | "
            f"Ans EM {delta_pp(metrics['answer_em'])}"
        )

    print("\n=== Stratified Breakdown (Non-Boolean / Boolean / 1-Para / 2-Para) ===")
    focus_arms = order
    for stratum_key in ("canonical_boolean", "labeled_paragraphs"):
        if stratum_key not in report["strata"]:
            continue
        for label, group in report["strata"][stratum_key].items():
            sub_arms = group["arms"]
            n_sub = sub_arms[focus_arms[0]]["n"]
            pieces = [
                f"{arm}={pct(sub_arms[arm]['answer_f1'])} (boolF1 {pct(sub_arms[arm]['boolean_mapped_f1'])}, abst {pct(sub_arms[arm]['abstained'])})"
                for arm in focus_arms
            ]
            print(f"- {stratum_key}={label} (n={n_sub}): " + " ; ".join(pieces))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot60", "test1003"), default="pilot60")
    parser.add_argument("--kaggle-bundle", type=Path, action="append", default=[],
                        help="Downloaded Kaggle ZIP or extracted folder (may be passed multiple times)")
    parser.add_argument("--extra-arm", action="append", default=[],
                        help="Additional arm as NAME=/path/to/predictions.jsonl (repeatable)")
    parser.add_argument("--bundle-dir", type=Path, help="Override VIMQA bundle directory")
    parser.add_argument("--bootstrap-reps", type=int)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for report.json & paired_questions.csv")
    args = parser.parse_args(argv)

    defaults = SPLIT_DEFAULTS[args.split]
    bundle_dir = args.bundle_dir or defaults["bundle"]
    reps = args.bootstrap_reps or defaults["bootstrap_reps"]

    manifest = verify_manifest(bundle_dir)
    split = "validation" if defaults["subset"] else "test"
    if (manifest["dataset"], manifest["split"]) != ("vimqa", split):
        raise ValueError(f"Expected the VIMQA {split} bundle")
    gold, sidecar = bundle_indices(bundle_dir)
    if len(gold) != manifest["count"] or gold.keys() != sidecar.keys():
        raise ValueError("VIMQA labels and sentence map must cover the same questions")
    ids = load_json(bundle_dir / f"{defaults['subset']}_ids.json") if defaults["subset"] else list(gold)

    temp_dirs = []
    arm_paths = {}

    def add_arm(name, path):
        if name in arm_paths:
            raise ValueError(f"Multiple exports for {name}")
        arm_paths[name] = path

    try:
        for bundle_src in args.kaggle_bundle:
            search_root = unpack_bundle(bundle_src, temp_dirs)
            before = len(arm_paths)
            for path in search_root.rglob("predictions.jsonl"):
                if path.parent.name in DISPLAY_ORDER:
                    add_arm(path.parent.name, path)
            if len(arm_paths) == before:
                raise ValueError(f"No recognized VIMQA predictions in {bundle_src}. Use --extra-arm NAME=PATH.")
        for spec in args.extra_arm:
            name, sep, raw_path = spec.partition("=")
            if not sep or not name.strip() or not raw_path:
                raise ValueError(f"--extra-arm must be NAME=PATH, got {spec!r}")
            add_arm(name.strip(), Path(raw_path))
        if not arm_paths:
            parser.error("Provide --kaggle-bundle or --extra-arm")

        sources = {arm: prediction_source(arm_paths[arm], manifest) for arm in ordered_arm_names(arm_paths)}
        loaded = {arm: index_predictions(path, ids) for arm, path in arm_paths.items()}
        scored = {
            arm: {rid: score_vimqa_row(arm, loaded[arm][rid], gold[rid], sidecar[rid]) for rid in ids}
            for arm in loaded
        }

        def summarize_group(group_ids):
            return {arm: summarize_arm([scored[arm][rid] for rid in group_ids]) for arm in ordered_arm_names(scored)}

        def compare_group(group_ids):
            memberships = [[tuple(gold[rid]["exact_gold_title_set"])] for rid in group_ids]
            candidate_pairs = [
                ("orig_en_llama", "orig_en_qwen"),
                ("orig_en_llama", "orig_vi_llama"),
                ("orig_en_llama", "orig_vi_qwen"),
                ("orig_en_qwen", "orig_vi_qwen"),
                ("orig_vi_llama", "orig_vi_qwen"),
                ("orig_vi_llama", "v4_vi_llama"),
                ("orig_vi_qwen", "v4_vi_qwen"),
                ("v4_vi_llama", "v4_vi_qwen"),
                ("cited_reader_vi_llama", "v4_vi_llama"),
            ]
            out = {}
            for left, right in candidate_pairs:
                if left in scored and right in scored:
                    out[f"{right}_minus_{left}"] = paired_compare(
                        [scored[left][rid] for rid in group_ids],
                        [scored[right][rid] for rid in group_ids],
                        memberships, reps, SEED,
                    )
            return out

        strata = {}
        for key in ("canonical_boolean", "labeled_paragraphs", "length_band"):
            buckets = defaultdict(list)
            for rid in ids:
                buckets[str(gold[rid][key]).lower()].append(rid)
            strata[key] = {
                label: {"arms": summarize_group(group_ids), "comparisons": compare_group(group_ids)}
                for label, group_ids in sorted(buckets.items())
            }

        report = {
            "dataset": "vimqa",
            "split": args.split,
            "n": len(ids),
            "bootstrap_reps": reps,
            "seed": SEED,
            "manifest_sha256": file_hash(bundle_dir / "manifest.json"),
            "sources": sources,
            "arms": summarize_group(ids),
            "comparisons": compare_group(ids),
            "strata": strata,
        }

        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        csv_arms = ordered_arm_names(scored)
        csv_rows = []
        for rid in ids:
            row = {
                "id": rid,
                "question": gold[rid]["question"],
                "gold_answer": gold[rid]["answer"],
                "canonical_boolean": gold[rid]["canonical_boolean"],
                "labeled_paragraphs": gold[rid]["labeled_paragraphs"],
                "length_band": gold[rid]["length_band"],
            }
            for arm in csv_arms:
                s = scored[arm][rid]
                row[f"{arm}_answer"] = s["predicted_answer"]
                row[f"{arm}_f1"] = round(s["answer_f1"], 4)
                row[f"{arm}_bool_f1"] = round(s["boolean_mapped_f1"], 4)
                row[f"{arm}_abstained"] = s["abstained"]
                row[f"{arm}_sent_recall"] = round(s["sentence_recall"], 4)
                if "cited_parse_status_counts" in report["arms"][arm]:
                    row[f"{arm}_parse_status"] = s["reader_parse_status"]
                    row[f"{arm}_unknown_citations"] = s["unknown_citations"]
                    row[f"{arm}_non_bool_en"] = s["non_bool_english_answer"]
                    row[f"{arm}_raw_response"] = s["reader_raw_response"].replace("\n", " | ")[:400]
            csv_rows.append(row)

        with (args.out / "paired_questions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)

        print_summary_table(report)
        print(f"\nSaved: {args.out / 'report.json'}")
        print(f"Saved: {args.out / 'paired_questions.csv'}")
    finally:
        for td in temp_dirs:
            td.cleanup()


if __name__ == "__main__":
    main()
