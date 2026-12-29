"""Prepare the VIMQA validation and test bundles from the official Parquet files."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from itercomp.serialization import file_hash
from vi_benchmark.data import (
    RELEASE_COUNTS, SENTENCE_SEPARATOR, indexed, read_parquet, verify_manifest,
    vimqa_context_length, vimqa_row, vimqa_subsets, write_bundle,
)


def prepare_vimqa(args):
    count = RELEASE_COUNTS[args.split]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=RELEASE_COUNTS, required=True)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--gold-only", type=Path, required=True)
    parser.add_argument("--validation-bundle", type=Path, help="Required when preparing test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "test" and not args.validation_bundle:
        parser.error("Test preparation requires --validation-bundle")
    print(json.dumps(prepare_vimqa(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
