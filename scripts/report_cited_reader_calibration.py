"""Score an archived reader and a cited reader on the same calibration contexts."""
import argparse
import csv
import json
from itertools import zip_longest
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import answer_scores, dump, read_jsonl, sha256, support
from scripts.score_sentence_support import score


def pair_predictions(gold, original, cited):
    paired = []
    for truth, old, new in zip_longest(gold, original, cited):
        if not (truth and old and new and truth["id"] == old["id"] == new["id"]):
            raise ValueError("Expected the complete ordered calibration split in both runs")
        for field in ("selected_evidence_ids", "compressed_context", "predicted_support_idxs"):
            if old[field] != new[field]:
                raise ValueError(f"Saved reader context differs for {truth['id']}: {field}")
        refs = [truth["answer"], *truth["answer_aliases"]]
        row = {"id": truth["id"]}
        for name, prediction in (("original", old), ("cited", new)):
            answer = prediction["predicted_answer"]
            em, f1 = answer_scores(answer, refs)
            row.update({f"{name}_answer": answer, f"{name}_em": em, f"{name}_f1": f1,
                        f"{name}_em_no_blank_credit": em if answer.strip() else 0,
                        f"{name}_f1_no_blank_credit": f1 if answer.strip() else 0})
        paragraphs = set(new["predicted_support_idxs"])
        gold_paragraphs = support(truth)
        paired.append(dict(row,
            paragraph_support_f1=2 * len(paragraphs & gold_paragraphs) / (len(paragraphs) + len(gold_paragraphs)),
            all_gold_paragraphs_retained=gold_paragraphs <= paragraphs,
            original_abstained=old.get("reader_abstained",
                                       (old.get("reader_raw_response") or "").strip() == "INSUFFICIENT_INFORMATION"),
            cited_abstained=new.get("reader_abstained", False),
            reader_error=bool(new["error"]),
            invalid_answer_line=new.get("reader_parse_status") == "invalid_answer_line",
            truncated=new.get("reader_output_truncated", False),
            unknown_citations=", ".join(new.get("reader_unknown_citation_ids", [])),
            uncited_facts=sum(not fact["sentence_ids"] for fact in new.get("reader_cited_facts", [])),
            missing_links=" | ".join(new.get("reader_missing_links", [])),
        ))
    if not paired:
        raise ValueError("No calibration predictions")
    return paired


def reader_comparison(rows):
    if not rows:
        return {"questions": 0}
    return {
        "questions": len(rows),
        "original_exact": sum(row["original_em_no_blank_credit"] for row in rows),
        "cited_exact": sum(row["cited_em_no_blank_credit"] for row in rows),
        "original_f1_no_blank_credit": 100 * mean(row["original_f1_no_blank_credit"] for row in rows),
        "cited_f1_no_blank_credit": 100 * mean(row["cited_f1_no_blank_credit"] for row in rows),
        "exact_gains": sum(row["cited_em_no_blank_credit"] > row["original_em_no_blank_credit"] for row in rows),
        "exact_losses": sum(row["cited_em_no_blank_credit"] < row["original_em_no_blank_credit"] for row in rows),
        "cited_covers_verified_chain": sum(row["cited_covers_verified_chain"] is True for row in rows),
        "cited_abstained": sum(row["cited_abstained"] for row in rows),
        "invalid_answer_line": sum(row["invalid_answer_line"] for row in rows),
        "truncated": sum(row["truncated"] for row in rows),
    }


def verifier_report(complete, predictions, telemetry):
    misses = [row for row in complete if not row["original_em_no_blank_credit"]]
    exact = [row for row in complete if row["original_em_no_blank_credit"]]
    recoveries = [row for row in misses if row["cited_em_no_blank_credit"]]
    with_verified_citations = [row for row in recoveries
                               if row["cited_covers_verified_chain"] and not row["unknown_citations"]]
    by_id = {row["id"]: row for row in predictions}
    audit = []
    for row in complete:
        prediction = by_id[row["id"]]
        cited_ids = set(prediction.get("reader_cited_sentence_ids", ())) & set(prediction["selected_evidence_ids"])
        audit.append(dict(row, question=prediction["question"],
                          cited_sentences=[sentence for sentence in prediction.get("segment_catalog", ())
                                           if sentence["id"] in cited_ids],
                          verifier_raw_response=prediction["reader_raw_response"]))
    return {
        "prior_complete_chain_misses": len(misses),
        "exact_recoveries": len(recoveries),
        "exact_recoveries_with_full_verified_chain_cited": len(with_verified_citations),
        "recovery_ids_for_grounding_review": [row["id"] for row in recoveries],
        "grounding_note": "Verified citation coverage measures overlap. Review whether each cited passage supports the answer.",
        "prior_complete_chain_exact": len(exact),
        "exact_losses": sum(not row["cited_em_no_blank_credit"] for row in exact),
        "additional_calls_total": sum(row["reader_llm_calls"] for row in predictions),
        "additional_cost_mean_per_question": telemetry["cited"],
        "estimated_draft_plus_verifier_cost_mean_per_question": {
            metric: telemetry["original"][metric] + telemetry["cited"][metric]
            for metric in telemetry["cited"]
        },
    }, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--cited", required=True, type=Path)
    parser.add_argument("--verifier-audit", action="store_true")
    args = parser.parse_args(argv)
    original, cited = (list(read_jsonl(path)) for path in (args.original, args.cited))
    paired = pair_predictions(read_jsonl(args.gold), original, cited)
    labels = list(read_jsonl(args.labels))
    retained = score(labels, cited, titles_in_context=True)
    cited_only = [dict(row, selected_evidence_ids=[
        sid for sid in row["selected_evidence_ids"] if sid in row.get("reader_cited_sentence_ids", ())
    ]) for row in cited]
    cited_coverage = score(labels, cited_only, titles_in_context=True)
    retained_by_id = {row["id"]: row["all_hops_usable"] for row in retained["per_question"]}
    cited_by_id = {row["id"]: row["all_hops_usable"] for row in cited_coverage["per_question"]}
    for row in paired:
        row["retained_verified_chain_complete"] = retained_by_id[row["id"]]
        row["cited_covers_verified_chain"] = cited_by_id[row["id"]]
    fully_verified = [row for row in paired if row["retained_verified_chain_complete"] is not None]
    complete = [row for row in fully_verified if row["retained_verified_chain_complete"]]
    evidence_fields = ("title_allowed_verified_hops", "usable_hops", "unresolved_hops",
                       "title_allowed_fully_labelled_questions", "usable_questions")
    summary = {
        "questions": len(paired),
        "split": "calibration",
        "verified_reader_comparison": {
            "all_hops_verified": reader_comparison(fully_verified),
            "complete_retained_chain": reader_comparison(complete),
            "complete_chain_original_exact": reader_comparison(
                [row for row in complete if row["original_em_no_blank_credit"]]),
            "complete_chain_original_nonexact": reader_comparison(
                [row for row in complete if not row["original_em_no_blank_credit"]]),
            "complete_chain_original_abstained": reader_comparison(
                [row for row in complete if row["original_abstained"]]),
            "complete_chain_original_nonexact_answer": reader_comparison(
                [row for row in complete if not row["original_abstained"] and not row["original_em_no_blank_credit"]]),
        },
        "paragraph_support_F1_both_readers": 100 * mean(row["paragraph_support_f1"] for row in paired),
        "all_gold_paragraphs_retained": sum(row["all_gold_paragraphs_retained"] for row in paired),
        "verified_sentence_coverage": {
            name: {key: report["summary"][key] for key in evidence_fields}
            for name, report in (("retained_both_readers", retained), ("cited_ids", cited_coverage))
        },
        "reader_telemetry": {
            name: {field: mean(row[field] for row in rows if row[field] is not None)
                   for field in ("reader_input_tokens", "reader_output_tokens", "reader_inference_seconds")}
            for name, rows in (("original", original), ("cited", cited))
        },
    }
    for name in ("original", "cited"):
        for metric in ("em", "f1", "em_no_blank_credit", "f1_no_blank_credit"):
            key = f"{name}_{metric}"
            summary[key] = 100 * mean(row[key] for row in paired)
    for name, path, rows in (("original", args.original, original), ("cited", args.cited, cited)):
        identity = json.loads((path.parent / "run_metadata.json").read_text(encoding="utf-8"))["identity"]
        cap = identity["reader"]["max_new_tokens"]
        summary[f"{name}_reader"] = {
            "revision": identity["reader"]["revision"],
            "prompt_sha256": identity["reader_prompt_sha256"],
            "max_new_tokens": cap,
            "output_cap_hits": sum((row["reader_output_tokens"] or 0) >= cap for row in rows),
        }
    gains = [row for row in paired if row["cited_em_no_blank_credit"] > row["original_em_no_blank_credit"]]
    summary["exact_gains_no_blank_credit"] = len(gains)
    summary["exact_losses_no_blank_credit"] = sum(
        row["cited_em_no_blank_credit"] < row["original_em_no_blank_credit"] for row in paired)
    summary["exact_gains_from_abstention"] = sum(row["original_abstained"] for row in gains)
    for field in ("original_abstained", "cited_abstained", "reader_error", "invalid_answer_line", "truncated",
                  "unknown_citations", "uncited_facts"):
        summary[f"questions_with_{field}"] = sum(bool(row[field]) for row in paired)
    output = args.cited.parent
    if args.verifier_audit:
        identity = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))["identity"]
        if identity.get("draft_predictions_sha256") != sha256(args.original):
            raise ValueError("The verifier comparison must use the exact archived draft predictions")
        summary["verifier_comparison"], audit = verifier_report(complete, cited, summary["reader_telemetry"])
        dump(output / "verifier_evidence_audit.json", audit)
    dump(output / "comparison.json", summary)
    with (output / "paired_questions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    print((output / "comparison.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
