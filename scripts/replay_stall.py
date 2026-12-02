"""Replay saved IterCOMP traces under stall_policy=stop, without loading any model.

A follow-up pass that adds no new evidence leaves the context, and therefore
the controller prompt, unchanged. Up to the first such pass, the original run
(stall_policy=none) and the stop policy perform exactly the same work, so the
stop-policy result can be derived from a saved trace:

* keep the judged passes before the first stalled pass,
* drop the stalled pass's controller call and every later pass,
* recompute iterations, controller calls/tokens and timing estimates.

The replay is only valid when the final evidence is unchanged, i.e. the saved
run never found new evidence after its first stall. Rows where it did are
reported and, by default, abort the replay. When the input holds reader
predictions, answers are copied (same context, same reader input), so the
output can be scored directly:

    python scripts/replay_stall.py --input <run>/predictions.jsonl --output-dir replay_stop
    python benchmark.py evaluate --gold data/benchmark/evaluation/gold.jsonl \
        --predictions replay_stop/predictions.jsonl --out replay_stop/scored

Timings are estimates: the removed controller wall time and the removed query
encoding/filter time are subtracted from the saved compression time. A real
stop-policy run (configs/itercomp_stall_stop.yaml) measures them directly.

This file deliberately lives outside src/itercomp: the compression contract
hashes every module there.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from itercomp.serialization import atomic_json, file_hash  # noqa: E402
from itercomp.stopping import NO_PROGRESS  # noqa: E402
from itercomp.telemetry import sum_known  # noqa: E402


class ContextWouldChange(ValueError):
    """The saved run gained evidence after a stall, so stopping would change the context."""


def first_stall_index(trace):
    return next((i for i, step in enumerate(trace) if i > 0 and step["no_new_evidence"]), None)


def replay_row(row):
    """Return (replayed_row, status). Status: error, no_stall or stalled."""
    trace = row.get("iteration_trace")
    if row.get("error") or not trace:
        return deepcopy(row), "error"
    stall = first_stall_index(trace)
    if stall is None:
        return deepcopy(row), "no_stall"
    kept, dropped = trace[:stall], trace[stall:]
    if kept[-1]["accumulated_evidence_ids"] != row["selected_evidence_ids"]:
        raise ContextWouldChange(row["id"])
    step_calls = [call for step in kept for call in step["controller_calls"]]
    n_calls = len(step_calls)
    saved_calls = row.get("controller_calls")
    if saved_calls is not None and [c["raw_response"] for c in saved_calls[:n_calls]] != [c["raw_response"] for c in step_calls]:
        raise ValueError(f"{row['id']}: top-level controller_calls do not match the per-iteration calls")
    calls = saved_calls[:n_calls] if saved_calls is not None else step_calls

    out = deepcopy(row)
    stalled_step = dropped[0]
    out["iteration_trace"] = deepcopy(kept)
    out["iterations"] = len(kept)
    out["stop_reason"] = NO_PROGRESS
    out["stall"] = {key: stalled_step[key] for key in ("query", "repeated_query", "retrieved_evidence_ids", "threshold")
                    if key in stalled_step}
    out["stall"]["detected_at_iteration"] = stalled_step["iteration"]
    for key in ("query_encoding_seconds", "filter_seconds"):
        if key in stalled_step:
            out["stall"][key] = stalled_step[key]
    out["controller_calls"] = deepcopy(calls)
    out["controller_llm_calls"] = n_calls
    out["controller_input_tokens"] = sum_known(*(c["input_tokens"] for c in calls))
    out["controller_output_tokens"] = sum_known(*(c["output_tokens"] for c in calls))
    out["controller_format_warning_count"] = sum(len(c.get("format_warnings", [])) for c in calls)

    # The stalled pass still encodes its query and filters; its controller call
    # and every later pass are skipped.
    saved_seconds = sum(step.get("controller_wall_seconds", 0.0) for step in dropped)
    saved_seconds += sum(step.get("query_encoding_seconds", 0.0) + step.get("filter_seconds", 0.0)
                         for step in dropped[1:])
    if row.get("compression_seconds") is not None:
        out["compression_seconds"] = row["compression_seconds"] - saved_seconds
    if row.get("reader_seconds") is not None and out.get("compression_seconds") is not None:
        out["total_seconds"] = out["compression_seconds"] + row["reader_seconds"]
    if row.get("reader_llm_calls") is not None:
        out["llm_calls"] = n_calls + row["reader_llm_calls"]
    if isinstance(out.get("embedding"), dict):
        skipped_queries = len(dropped) - 1
        for key in ("forward_calls", "encoded_texts"):
            if key in out["embedding"]:
                out["embedding"][key] -= skipped_queries

    # A replayed row is derived data, never a sealed compression artifact.
    source_sha = out.pop("artifact_sha256", None)
    out.pop("run_identity_sha256", None)
    out["replay"] = {"policy": "stall_policy=stop replayed from a stall_policy=none trace",
                     "source_artifact_sha256": source_sha,
                     "dropped_iterations": [step["iteration"] for step in dropped],
                     "saved_controller_calls": len(row.get("controller_calls") or []) - n_calls,
                     "saved_seconds_estimate": saved_seconds,
                     "stalled_reply_matches_previous": stalled_step["controller_calls"][-1]["raw_response"]
                     == kept[-1]["controller_calls"][-1]["raw_response"]}
    return out, "stalled"


def totals(rows):
    def total(key):
        values = [r.get(key) for r in rows]
        return sum(values) if values and all(isinstance(v, (int, float)) for v in values) else None
    result = {key: total(key) for key in ("iterations", "controller_llm_calls", "controller_input_tokens",
                                          "controller_output_tokens", "compression_seconds", "reader_input_tokens",
                                          "reader_output_tokens", "llm_calls")}
    parts = [result[k] for k in ("controller_input_tokens", "controller_output_tokens",
                                 "reader_input_tokens", "reader_output_tokens")]
    result["total_llm_tokens"] = sum(parts) if all(p is not None for p in parts) else None
    n = len(rows)
    result["mean_per_sample"] = {k: (v / n if v is not None and n else None) for k, v in result.items()}
    return result


def replay(input_path, output_dir, allow_context_change=False):
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; use a fresh directory")
    originals, replayed, status_counts, changed = [], [], {}, []
    with Path(input_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                new, status = replay_row(row)
            except ContextWouldChange:
                changed.append(row["id"])
                new, status = deepcopy(row), "context_would_change"
            originals.append(row)
            replayed.append(new)
            status_counts[status] = status_counts.get(status, 0) + 1
    if changed and not allow_context_change:
        raise ContextWouldChange(f"{len(changed)} samples gained evidence after a stall, so stopping would change "
                                 f"their context: {changed[:10]}. Pass --allow-context-change to keep them unreplayed.")
    stalled = [r for r in replayed if r.get("replay")]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in replayed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    before, after = totals(originals), totals(replayed)
    summary = {
        "input": str(Path(input_path).resolve()), "input_sha256": file_hash(input_path),
        "rows": len(replayed), "status_counts": status_counts,
        "context_would_change_ids": changed,
        "stalled_replies_matching_previous": sum(r["replay"]["stalled_reply_matches_previous"] for r in stalled),
        "stop_reasons_before": count(originals, "stop_reason"),
        "stop_reasons_after": count(replayed, "stop_reason"),
        "before": before, "after": after,
        "relative_change": {k: (after[k] / before[k] - 1 if before[k] and after[k] is not None else None)
                            for k in before if k != "mean_per_sample"},
        "notes": ["Final evidence, compressed context and reader answers are unchanged for every replayed row.",
                  "Seconds are estimates derived from saved per-pass timings."],
    }
    atomic_json(out / "summary.json", summary)
    return summary


def count(rows, key):
    result = {}
    for row in rows:
        result[row.get(key)] = result.get(row.get(key), 0) + 1
    return dict(sorted(result.items(), key=lambda item: str(item[0])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="compression_results.jsonl or reader predictions.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--allow-context-change", action="store_true")
    args = parser.parse_args(argv)
    summary = replay(args.input, args.output_dir, args.allow_context_change)
    print(json.dumps({k: summary[k] for k in ("rows", "status_counts", "stop_reasons_after", "relative_change")},
                     indent=2))
    return summary


if __name__ == "__main__":
    main()
