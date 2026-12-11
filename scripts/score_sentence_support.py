"""Score final IterCOMP selections against reviewed calibration sentence sets."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import read_jsonl  # noqa: E402


LABELS = ROOT / "data/benchmark/calibration/sentence_labels.jsonl"


def by_id(rows, kind):
    indexed = {}
    for row in rows:
        rid = row["id"]
        if rid in indexed:
            raise ValueError(f"Duplicate {kind} ID: {rid}")
        indexed[rid] = row
    if not indexed:
        raise ValueError(f"Empty {kind} input")
    return indexed


def checked_selection(label, prediction):
    rid = label["id"]
    if prediction.get("question", label["question"]) != label["question"]:
        raise ValueError(f"Question differs from the annotated split: {rid}")
    error = prediction.get("error")
    if error and error.get("stage") != "read":
        return set(), True
    selected = prediction["selected_evidence_ids"]
    catalog_rows = prediction["segment_catalog"]
    catalog = {s["id"]: s for s in catalog_rows}
    if len(catalog) != len(catalog_rows):
        raise ValueError(f"Duplicate sentence IDs in segment catalog: {rid}")
    if not isinstance(selected, list) or len(set(selected)) != len(selected) or not set(selected) <= catalog.keys():
        raise ValueError(f"Invalid selected sentence IDs: {rid}")
    for hop in label["hops"]:
        for annotated in hop["sentences"]:
            sid = annotated["sentence_id"]
            segment = catalog.get(sid, {})
            if any(segment.get(k) != annotated[k] for k in ("text", "start_char", "end_char")):
                raise ValueError(f"Sentence segmentation differs from labels: {rid} {sid}")
    return set(selected), False


def score(labels, predictions, allow_partial=False):
    labels = by_id(labels, "label")
    predictions = by_id(predictions, "prediction")
    extra = predictions.keys() - labels.keys()
    absent = labels.keys() - predictions.keys()
    if extra or (absent and not allow_partial):
        raise ValueError(f"ID mismatch: {len(absent)} missing, {len(extra)} outside the label set")
    totals = Counter()
    per_question = []
    for rid, label in labels.items():
        if rid not in predictions:
            continue
        selected, compression_failed = checked_selection(label, predictions[rid])
        totals["compression_errors"] += compression_failed
        hop_rows = []
        for hop in label["hops"]:
            status = hop["status"]
            totals[status] += 1
            body_sets = [s["sentence_ids"] for s in hop["evidence_sets"] if not s["requires_title"]]
            satisfied = [ids for ids in body_sets if set(ids) <= selected]
            covered = bool(satisfied) if body_sets else None
            totals["covered_hops"] += bool(covered)
            hop_rows.append({"hop": hop["hop"], "status": status, "covered": covered, "matched_sets": satisfied})
        eligible = label["body_hops_complete"]
        full = all(v["covered"] is True for v in hop_rows) if eligible else None
        totals["fully_labelled_questions"] += eligible
        totals["covered_questions"] += bool(full)
        per_question.append({"id": rid, "compression_failed": compression_failed,
                             "all_hops_covered": full, "hops": hop_rows})
    n, hits = totals["verified"], totals["covered_hops"]
    nq, hitq = totals["fully_labelled_questions"], totals["covered_questions"]
    summary = {"questions_scored": len(per_question), "compression_errors": totals["compression_errors"],
               "body_verified_hops": n, "covered_hops": hits, "hop_coverage": hits / n if n else None,
               "unresolved_hops": totals["unresolved"], "title_required_hops": totals["title_required"],
               "fully_labelled_questions": nq, "covered_questions": hitq,
               "complete_chain_coverage": hitq / nq if nq else None}
    return {"summary": summary, "per_question": per_question}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path, help="Predictions or compression JSONL, or its ZIP export")
    parser.add_argument("--member", help="Path to the JSONL inside a ZIP export")
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--allow-partial", action="store_true", help="Score an explicitly requested subset")
    parser.add_argument("--out", type=Path, help="Write summary and per-question results to a new JSON file")
    args = parser.parse_args()
    labels = read_jsonl(args.labels)
    if args.member:
        with ZipFile(args.predictions) as archive, archive.open(args.member) as f:
            result = score(labels, (json.loads(line) for line in f if line.strip()), args.allow_partial)
    else:
        result = score(labels, read_jsonl(args.predictions), args.allow_partial)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
