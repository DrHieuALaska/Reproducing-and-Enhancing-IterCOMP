"""Prepare VIMQA and benchmark or freeze VixSTORY retrieval."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from itercomp.config import canonical_hash, load_config
from itercomp.serialization import atomic_json, file_hash
from vi_benchmark.data import (
    CORPUS_COUNT, RELEASE_COUNTS, SENTENCE_SEPARATOR, indexed, read_parquet, stratified_ids,
    verify_manifest, vimqa_context_length, vimqa_row, vimqa_subsets, vixstory_corpus,
    vixstory_gold, vixstory_inputs, vixstory_stratum, write_bundle,
)
from vi_benchmark.retrieval import TOP_K, rank_corpus, retrieval_summary, settings

VIXSTORY_CONFIG = ROOT / "configs/itercomp_vixstory.yaml"


def retrieval_embedding(path):
    expected = load_config(VIXSTORY_CONFIG).embedding
    embedding = load_config(path).embedding
    if settings("hybrid", embedding) != settings("hybrid", expected):
        raise ValueError("Stage-1 hybrid retrieval requires the pinned VixSTORY BGE-M3 settings")
    return embedding


def prepare_vimqa(args):
    count = RELEASE_COUNTS["vimqa"][args.split]
    default = indexed(read_parquet(args.qa, count))
    gold_only = indexed(read_parquet(args.gold_only, count))
    if default.keys() != gold_only.keys():
        raise ValueError("VIMQA default and gold_only releases must contain identical IDs")
    validation_checksum = None
    if args.split == "validation":
        cutoff = sorted(vimqa_context_length(row) for row in default.values())[count // 2]
    else:
        validation = verify_manifest(args.validation_bundle)
        if (validation["dataset"], validation["split"]) != ("vimqa", "validation"):
            raise ValueError("Expected a frozen VIMQA validation bundle for the length cutoff")
        cutoff = validation["validation_median_context_chars"]
        validation_checksum = file_hash(args.validation_bundle / "manifest.json")
    inputs, gold, sentence_map = map(list, zip(*(vimqa_row(row, gold_only[rid], cutoff)
                                                 for rid, row in default.items())))
    subsets = vimqa_subsets(gold) if args.split == "validation" else {}
    manifest = write_bundle(args.output, {"inputs.jsonl": inputs, "gold.jsonl": gold,
                                          "sentence_map.jsonl": sentence_map}, subsets,
                            {"dataset": "vimqa", "split": args.split, "count": count,
                             "source_sha256": {"default": file_hash(args.qa), "gold_only": file_hash(args.gold_only)},
                             "sentence_separator": SENTENCE_SEPARATOR, "oracle_exact_matches": count,
                             "validation_bundle_sha256": validation_checksum,
                             "validation_median_context_chars": cutoff},
                            oracle_gold=True)
    return manifest


def load_vixstory(args, split):
    rows = read_parquet(args.qa, RELEASE_COUNTS["vixstory"][split])
    corpus = vixstory_corpus(read_parquet(args.corpus, CORPUS_COUNT))
    gold = vixstory_gold(rows, corpus)
    questions = [(row["id"], row["question"]) for row in rows]
    return questions, corpus, gold


def compare_retrievers(args):
    questions, corpus, gold = load_vixstory(args, "validation")
    embedding = retrieval_embedding(args.config)
    retrievers = {}
    for method in ("bm25",) if args.bm25_only else ("bm25", "hybrid"):
        rankings, build_seconds = rank_corpus(questions, corpus, method, max(TOP_K), embedding)
        retrievers[method] = {"settings": settings(method, embedding), "index_seconds": build_seconds,
                              "ranked_ids_sha256": {str(k): ranking_digest(rankings, k) for k in TOP_K},
                              "evaluation": {str(k): retrieval_summary(questions, gold, rankings, k) for k in TOP_K}}
    report = {"dataset": "vixstory", "split": "validation", "count": len(questions), "retrievers": retrievers,
              "source_sha256": {"qa": file_hash(args.qa), "corpus": file_hash(args.corpus)}}
    atomic_json(args.output, report)
    return report


def ranking_digest(rankings, k):
    return canonical_hash([[pid for pid, _ in ranking[:k]] for ranking, _ in rankings])


def freeze_vixstory(args):
    questions, corpus, gold = load_vixstory(args, args.split)
    embedding = retrieval_embedding(args.config)
    report = json.loads(args.retrieval_report.read_text(encoding="utf-8"))
    sources = {"qa": file_hash(args.qa), "corpus": file_hash(args.corpus)}
    if (report["dataset"], report["split"], report["count"]) != ("vixstory", "validation", 246):
        raise ValueError("Expected official VixSTORY validation retrieval comparison")
    if set(report["retrievers"]) != {"bm25", "hybrid"} or any(
            set(result["evaluation"]) != {"10", "15"} for result in report["retrievers"].values()):
        raise ValueError("Compare BM25 and BGE-M3 hybrid at both K=10 and K=15 before freezing retrieval")
    if (report["source_sha256"]["corpus"] != sources["corpus"]
            or args.split == "validation" and report["source_sha256"]["qa"] != sources["qa"]):
        raise ValueError("Corpus or validation QA changed after the retrieval comparison")
    selected = {"method": args.retriever, "k": args.k, "settings": settings(args.retriever, embedding),
                "validation_report_sha256": file_hash(args.retrieval_report)}
    if selected["settings"] != report["retrievers"][args.retriever]["settings"]:
        raise ValueError("Selected retriever settings differ from the validation comparison")
    validation_checksum = None
    if args.split == "test":
        validation = verify_manifest(args.validation_bundle)
        if (validation["dataset"], validation["split"]) != ("vixstory", "validation") or validation["retriever"] != selected:
            raise ValueError("Test retrieval must use the same configuration frozen for the validation pilot")
        lock = json.loads(args.pilot_lock.read_text(encoding="utf-8"))
        validation_checksum = file_hash(args.validation_bundle / "manifest.json")
        if (lock["validation_bundle_sha256"] != validation_checksum
                or lock["configuration"]["dataset"] != "vixstory" or lock["configuration"]["retriever"] != selected):
            raise ValueError("VixSTORY pilot lock does not match the validation retrieval bundle")
    rankings, build_seconds = rank_corpus(questions, corpus, args.retriever, args.k, embedding)
    if args.split == "validation":
        expected = report["retrievers"][args.retriever]["ranked_ids_sha256"][str(args.k)]
        if ranking_digest(rankings, args.k) != expected:
            raise ValueError("Validation ranking order changed since the retrieval comparison")
    files = vixstory_inputs(questions, gold, corpus, rankings, args.retrieved_gold)
    if args.split == "validation":
        subsets = {"pilot_ids.json": stratified_ids(list(gold.values()), 60, vixstory_stratum),
                   "dry_run_ids.json": stratified_ids(list(gold.values()), 10, vixstory_stratum)}
    else:
        audit = stratified_ids(list(gold.values()), args.audit_size, vixstory_stratum)
        subsets = {"audit_ids.json": audit}
        if args.priority_size is not None:
            first = stratified_ids(list(gold.values()), args.priority_size, vixstory_stratum, seed=43)
            # Fix audit IDs independently so a quota-limited slice cannot redefine the audit sample.
            first_ids = set(first)
            remainder = [rid for rid in gold if rid not in first_ids]
            subsets.update({"priority_ids.json": first, "remaining_ids.json": remainder})
    return write_bundle(args.output, files, subsets,
                        {"dataset": "vixstory", "split": args.split, "count": len(questions),
                         "corpus_count": len(corpus), "full_gold_exact_matches": len(questions),
                         "retriever": selected, "index_seconds": build_seconds, "source_sha256": sources,
                         "validation_bundle_sha256": validation_checksum,
                         "pool_metrics": retrieval_summary(questions, gold, rankings, args.k)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    vimqa = commands.add_parser("vimqa")
    compare = commands.add_parser("compare-retrieval")
    freeze = commands.add_parser("vixstory")
    check = commands.add_parser("check-vixstory")
    for command in (vimqa, compare, freeze, check):
        command.add_argument("--qa", type=Path, required=True, help="Official QA split Parquet file")
    for command in (compare, freeze, check):
        command.add_argument("--corpus", type=Path, required=True)
    for command in (vimqa, freeze, check):
        command.add_argument("--split", choices=("validation", "test"), required=True)
    for command in (vimqa, freeze):
        command.add_argument("--validation-bundle", type=Path, help="Required when preparing test")
    for command in (vimqa, compare, freeze, check):
        command.add_argument("--output", type=Path, required=command is not check)
    for command in (compare, freeze):
        command.add_argument("--config", default=VIXSTORY_CONFIG)
    vimqa.add_argument("--gold-only", type=Path, required=True)
    compare.add_argument("--bm25-only", action="store_true", help="CPU diagnostic; cannot freeze the experiment")
    freeze.add_argument("--retrieval-report", type=Path, required=True)
    freeze.add_argument("--retriever", choices=("bm25", "hybrid"), default="hybrid")
    freeze.add_argument("--k", type=int, choices=TOP_K, default=10)
    freeze.add_argument("--retrieved-gold", action="store_true")
    freeze.add_argument("--pilot-lock", type=Path, help="Reviewed pilot lock, required for test materialization")
    freeze.add_argument("--audit-size", type=int, choices=range(50, 101), default=80, metavar="50–100")
    freeze.add_argument("--priority-size", type=int, choices=range(600, 1700), metavar="600–1699")
    args = parser.parse_args()
    if args.command in {"vimqa", "vixstory"} and args.split == "test" and not args.validation_bundle:
        parser.error("Test materialization requires --validation-bundle")
    if args.command == "vixstory" and args.split == "test" and not args.pilot_lock:
        parser.error("VixSTORY test materialization requires --pilot-lock")
    if args.command == "check-vixstory":
        questions, corpus, gold = load_vixstory(args, args.split)
        result = {"dataset": "vixstory", "split": args.split, "corpus_count": len(corpus),
                  "full_gold_exact_matches": len(gold), "qa_count": len(questions),
                  "source_sha256": {"qa": file_hash(args.qa), "corpus": file_hash(args.corpus)}}
        if args.output:
            atomic_json(args.output, result)
    else:
        action = {"vimqa": prepare_vimqa, "compare-retrieval": compare_retrievers, "vixstory": freeze_vixstory}
        result = action[args.command](args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
