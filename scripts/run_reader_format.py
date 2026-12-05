"""Structured-context IterCOMP: rerun only the reader on saved compression results.

For every requested condition (see format_context.CONDITIONS) the saved
selection is re-rendered and read by the configured reader with the
unchanged reader prompt. The encoder and controller are never loaded; the
reader is loaded once for all conditions.

    python scripts/run_reader_format.py \
        --artifacts <run>/compression_results.jsonl \
        --inputs data/benchmark/calibration/inputs.jsonl \
        --output-root runs/structured_context_calibration --conditions A B C D R

Each condition is written to <output-root>/<condition>/predictions.jsonl in
the benchmark prediction format, so it is scored exactly like other runs:

    python scripts/evaluate_run.py --gold data/benchmark/calibration/gold.jsonl \
        --predictions <output-root>/B/predictions.jsonl --out <output-root>/B/reports

--artifacts accepts a compression_results.jsonl or a predictions.jsonl of an
earlier IterCOMP run (stall_policy none or stop: both select the same
sentences). Before any model is loaded, every record is checked: the question
must match the input file and condition A must reproduce the saved
compressed_context exactly. Runs resume per condition; an existing output
whose settings differ is refused.

This file deliberately lives outside src/itercomp: the compression contract
hashes every module there.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from itercomp.artifacts import artifact_digest  # noqa: E402
from itercomp.backends import create_backend  # noqa: E402
from itercomp.config import canonical_hash, load_config  # noqa: E402
from itercomp.dataset import read_jsonl  # noqa: E402
from itercomp.pipeline import ReaderPipeline  # noqa: E402
from itercomp.prompt_builder import load_prompts, prompt_hashes  # noqa: E402
from itercomp.serialization import append_jsonl, atomic_json, file_hash, recover_jsonl, utc_now  # noqa: E402
import format_context as fc  # noqa: E402

# Reader outputs of an earlier run; dropped so no stale value survives.
READER_FIELDS = (
    "predicted_answer", "predicted_answerable", "reader_raw_response", "reader_input_tokens",
    "reader_output_tokens", "reader_timings", "reader_llm_calls", "reader_calls", "reader_seconds",
    "reader_inference_seconds", "total_seconds", "llm_calls", "reader_config_sha256", "reader_tokenizer",
    "reference_tokenizer", "reference_raw_context_tokens", "reference_compressed_context_tokens",
    "run_identity_sha256")


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_artifacts(path, inputs_path, limit=None):
    """Read and verify saved IterCOMP records; returns (rows, input paragraphs by ID, stats)."""
    inputs = {row["id"]: row for row in read_jsonl(inputs_path)}
    rows, seen = [], set()
    stats = {"records": 0, "compression_errors": 0, "artifact_checksums_verified": 0}
    for row in read_jsonl(path):
        if limit is not None and len(rows) >= limit:
            break
        rid = row["id"]
        if rid in seen:
            raise ValueError(f"Duplicate record: {rid}")
        seen.add(rid)
        if rid not in inputs or inputs[rid]["question"] != row["question"]:
            raise ValueError(f"{rid}: record does not match the input file")
        if row.get("method") != "itercomp":
            raise ValueError(f"{rid}: expected IterCOMP records, got method={row.get('method')}")
        # A pure compression artifact still carries its own checksum.
        if "artifact_sha256" in row and "reader_calls" not in row:
            if row["artifact_sha256"] != artifact_digest(row):
                raise ValueError(f"{rid}: compression artifact checksum mismatch")
            stats["artifact_checksums_verified"] += 1
        if compression_failed(row):
            stats["compression_errors"] += 1
        else:
            fc.check_baseline(row)
        rows.append(row)
        stats["records"] += 1
    if not rows:
        raise ValueError("No records to read")
    return rows, {rid: inputs[rid]["paragraphs"] for rid in seen}, stats


def compression_failed(row):
    error = row.get("error")
    return bool(error) and not (isinstance(error, dict) and error.get("stage") == "read")


def base_record(row, keep_rankings):
    record = {k: deepcopy(v) for k, v in row.items() if k not in READER_FIELDS}
    if record.get("error") and not compression_failed(row):
        record["error"] = None  # an earlier reader failure is retried
    if not keep_rankings:
        for step in record.get("iteration_trace") or []:
            step.pop("ranked_evidence", None)
    return record


def build_record(row, condition, paragraphs, keep_rankings=False):
    """The artifact handed to ReaderPipeline: same compression, re-rendered context."""
    cond = fc.CONDITIONS[condition]
    fmt = {"condition": cond.name, "titles": cond.titles, "order": cond.order, "raw": cond.raw,
           "description": cond.description}
    if cond.raw:
        return {"id": row["id"], "question": row["question"], "method": "raw_titles",
                "raw_context": row["raw_context"], "compressed_context": fc.render(row, cond, paragraphs),
                "predicted_support_idxs": sorted(p["idx"] for p in paragraphs), "error": None,
                "stop_reason": "raw", "iterations": 0, "compression_seconds": 0.0,
                "controller_llm_calls": 0, "controller_input_tokens": 0, "controller_output_tokens": 0,
                "context_format": fmt}
    record = base_record(row, keep_rankings)
    record["context_format"] = fmt
    if not compression_failed(row):
        record["source_compressed_context"] = row["compressed_context"]
        record["compressed_context"] = fc.render(row, cond)
    return record


def run_identity(condition, artifacts_path, ids, config, prompts):
    return {"stage": "read_structured_context", "condition": condition,
            "context_format": asdict(fc.CONDITIONS[condition]),
            "artifacts_sha256": file_hash(artifacts_path), "selected_ids": ids,
            "reader": asdict(config.reader), "reader_prompt_sha256": prompt_hashes(prompts)["reader"],
            "format_source_sha256": file_hash(Path(fc.__file__))}


def open_condition(directory, identity, ids):
    """Return (metadata, done IDs); refuse an existing run with different settings."""
    directory.mkdir(parents=True, exist_ok=True)
    meta_path = directory / "run_metadata.json"
    out = directory / "predictions.jsonl"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["identity"] != identity:
            raise ValueError(f"{directory}: existing run has different settings; use a new --output-root")
    elif out.exists():
        raise FileExistsError(f"{out} exists without run_metadata.json")
    else:
        meta = {"identity": identity, "created_at": utc_now(), "sessions": []}
    done = {r["id"] for r in recover_jsonl(out, repair=True, collect=False)}
    if not done <= set(ids):
        raise ValueError(f"{out} holds IDs outside this run")
    return meta, done


def finish_condition(directory, meta, ids, done):
    out = directory / "predictions.jsonl"
    complete = done == set(ids)
    meta.update(status="complete" if complete else "partial", completed=len(done), expected=len(ids),
                output_sha256=file_hash(out) if out.exists() else None, updated_at=utc_now())
    atomic_json(directory / "run_metadata.json", meta)
    return complete


def run(config, artifacts_path, inputs_path, output_root, conditions, limit=None, keep_rankings=False,
        backend=None, log=print):
    unknown = [c for c in conditions if c not in fc.CONDITIONS]
    if unknown or not conditions:
        raise ValueError(f"Unknown conditions {unknown}; choose from {sorted(fc.CONDITIONS)}")
    rows, paragraphs, stats = load_artifacts(artifacts_path, inputs_path, limit)
    log(f"verified {stats['records']} records ({stats['compression_errors']} compression errors, "
        f"{stats['artifact_checksums_verified']} artifact checksums); condition A reproduces every saved context")
    prompts = load_prompts(config)
    ids = [r["id"] for r in rows]
    output_root = Path(output_root)
    plans = []
    for condition in conditions:
        directory = output_root / condition
        identity = run_identity(condition, artifacts_path, ids, config, prompts)
        meta, done = open_condition(directory, identity, ids)
        plans.append((condition, directory, meta, done))
    if all(done == set(ids) for _, _, _, done in plans):
        log("all conditions already complete")
        return {c: d / "predictions.jsonl" for c, d, _, _ in plans}

    owns_backend = backend is None
    if owns_backend:
        backend = create_backend(config.reader)
        backend.preflight()
        backend.prepare()
    try:
        pipeline = ReaderPipeline(config, prompts, backend)
        for condition, directory, meta, done in plans:
            session = {"started_at": utc_now(), "git_commit": git_commit(),
                       "reader_initialization": getattr(backend, "initialization", None)}
            meta["sessions"].append(session)
            start = time.perf_counter()
            out = directory / "predictions.jsonl"
            try:
                for row in rows:
                    if row["id"] in done:
                        continue
                    record = pipeline.read(build_record(row, condition, paragraphs[row["id"]], keep_rankings))
                    record["reader_config_sha256"] = canonical_hash(asdict(config.reader))
                    record["reader_tokenizer"] = {"model_id": config.reader.tokenizer_id or config.reader.model_id,
                                                  "revision": config.reader.tokenizer_revision or config.reader.revision,
                                                  "synthetic": config.reader.backend == "mock"}
                    append_jsonl(out, record)
                    done.add(row["id"])
                    if len(done) % 50 == 0 or len(done) == len(ids):
                        log(f"[{condition}] {len(done)}/{len(ids)}")
            finally:
                session["seconds"] = time.perf_counter() - start
                session["ended_at"] = utc_now()
                finish_condition(directory, meta, ids, done)
    finally:
        if owns_backend:
            backend.close()
    return {c: d / "predictions.jsonl" for c, d, _, _ in plans}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", required=True, help="compression_results.jsonl or predictions.jsonl of an IterCOMP run")
    parser.add_argument("--inputs", required=True, help="input-only JSONL of the same split")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--conditions", nargs="+", default=["A", "B", "C", "D"], choices=sorted(fc.CONDITIONS))
    parser.add_argument("--config", default="configs/itercomp_stall_stop.yaml",
                        help="only its reader settings and reader prompt are used")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--keep-rankings", action="store_true",
                        help="keep per-pass full rankings in the output (large); dropped by default")
    parser.add_argument("--reader-device")
    parser.add_argument("--reader-model")
    parser.add_argument("--reader-revision", help="pin the checkpoint revision of the archived reader run")
    args = parser.parse_args(argv)
    overrides = {"reader": {k: v for k, v in (("device", args.reader_device), ("model_id", args.reader_model),
                                              ("revision", args.reader_revision)) if v}}
    config = load_config(args.config, overrides)
    paths = run(config, args.artifacts, args.inputs, args.output_root, args.conditions, args.limit, args.keep_rankings)
    for condition, path in paths.items():
        print(f"{condition}: {path}")


if __name__ == "__main__":
    main()
