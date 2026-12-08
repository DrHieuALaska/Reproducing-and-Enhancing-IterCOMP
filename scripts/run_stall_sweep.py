"""Run and compare stall-aware conditions on one split (cloud GPU for real models).

Each condition runs compression + reader (scripts/run_experiment.py --stage both)
in its own directory, then CPU scoring (scripts/evaluate_run.py). Finished runs
are skipped and interrupted ones resumed, so rerunning the identical command is
safe. A summary table is written to <output-root>/sweep_summary.{json,csv}.

Conditions (names for --runs):
  baseline       stall_policy=none (original algorithm)
  stop           stall_policy=stop (phase 1)
  followup_top2  keep the top two when a follow-up finds at least three unseen percentile hits
  followup_verified  let Mistral choose up to two of the top five at the same gate
  verified       check up to five unseen sentences from the stalled query without rewriting it
  explore_m<k>   stall_policy=explore, explore_top_m=k (phase 2), e.g. explore_m2
  explore_once   add one highest-ranked unseen sentence at the first stall
  one_retry      rewrite the follow-up once at the first stall
  one_retry_verified  verify at most five unseen rewritten-query hits and add at most one
  control_k<p>   stall_policy=none with percentile p (matched-ratio control), e.g. control_k87.5

Example (Kaggle, after building the resolved config in the notebook):
  python scripts/run_stall_sweep.py --config /kaggle/working/stall_explore.yaml \
      --split calibration --output-root /kaggle/working/stall_sweep \
      --runs explore_m1 explore_m2 explore_m3

With configs/mock_synthetic.yaml it runs on CPU for software tests only.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from benchmark import normalize, read_jsonl
from itercomp.config import FOLLOWUP_SELECTION_MIN_HITS, FOLLOWUP_SELECTION_POLICIES, REWRITE_STALL_POLICIES
from itercomp.telemetry import sum_known

METRICS = ("answer_em", "answer_f1", "support_f1", "all_support_recovered", "compression_ratio",
           "iterations", "llm_calls", "total_llm_tokens", "compressed_context_tokens", "compression_seconds",
           "controller_input_tokens", "controller_output_tokens")
FOLLOWUP_METRICS = ("followup_gate_passes", "followup_queries_with_missing_phrase",
                    "followup_queries_with_phrase_hit", "post_gate_queries_with_missing_phrase",
                    "post_gate_queries_with_phrase_hit", "followup_verifier_fallbacks")


def condition_args(name):
    """CLI overrides for a named condition."""
    if name == "baseline":
        return ["--stall-policy", "none"]
    if name in ("stop", "verified", *REWRITE_STALL_POLICIES, *FOLLOWUP_SELECTION_POLICIES):
        return ["--stall-policy", name]
    if name == "explore_once":
        return ["--stall-policy", "explore_once", "--explore-top-m", "1"]
    match = re.fullmatch(r"explore_m(\d+)", name)
    if match and int(match.group(1)) >= 1:
        return ["--stall-policy", "explore", "--explore-top-m", match.group(1)]
    match = re.fullmatch(r"control_k(\d+(?:\.\d+)?)", name)
    if match and 0 <= float(match.group(1)) <= 100:
        return ["--stall-policy", "none", "--percentile", match.group(1)]
    raise ValueError(f"Unknown condition {name!r}; use baseline, stop, verified, followup_top2, followup_verified, "
                     "explore_m<k>, explore_once, one_retry, one_retry_verified or control_k<p>")


def run_status(path):
    meta = Path(path) / "run_metadata.json"
    if not meta.exists():
        return None
    data = json.loads(meta.read_text(encoding="utf-8"))
    return data.get("status"), data.get("selected_subset_complete")


def run_condition(name, config, split, data_dir, output_root, limit=None):
    tag = "full" if limit is None else f"limit{limit}"
    run_dir = Path(output_root) / f"{split}_{name}_{tag}"
    status = run_status(run_dir)
    inputs = Path(data_dir) / split / "inputs.jsonl"
    gold = Path(data_dir) / split / "gold.jsonl"
    if status and status[1]:
        print(f"[{name}] already complete: {run_dir}", flush=True)
    else:
        cmd = [sys.executable, str(ROOT / "scripts/run_experiment.py"), "--config", str(config),
               "--inputs", str(inputs), "--split", split, "--stage", "both", "--method", "itercomp",
               "--output-dir", str(run_dir), *condition_args(name)]
        if limit is not None:
            cmd += ["--limit", str(limit)]
        if run_dir.exists():
            cmd.append("--resume")
        print(f"[{name}] running: {' '.join(cmd[2:])}", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
    reports = run_dir / "reports"
    if not (reports / "scored" / "summary.json").exists():
        if reports.exists() and any(reports.iterdir()):
            raise FileExistsError(f"{reports} exists without a summary; use a fresh run directory or move it aside to rescore")
        if reports.exists():
            reports.rmdir()
        with TemporaryDirectory(prefix=".scoring-", dir=run_dir) as temporary:
            staged_reports = Path(temporary) / "reports"
            cmd = [sys.executable, str(ROOT / "scripts/evaluate_run.py"), "--gold", str(gold),
                   "--predictions", str(run_dir / "predictions.jsonl"), "--out", str(staged_reports)]
            if limit is not None:
                cmd.append("--allow-partial")
            subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            staged_reports.rename(reports)
    return run_dir


def stall_verification(row):
    return row.get("stall_verification") or row.get("stall_rewrite", {}).get("verification")


def hop_phrase_locations(row, gold):
    """Sentence IDs containing normalized hop phrases in their gold paragraphs."""
    catalog = [(s["id"], s["paragraph_idx"], f" {normalize(s['text'])} ") for s in row["segment_catalog"]]
    for hop in gold["question_decomposition"]:
        answer = normalize(hop["answer"])
        if answer:
            matches = {sid for sid, pid, text in catalog
                       if pid == hop["paragraph_support_idx"] and f" {answer} " in text}
            if matches:
                yield matches


def first_stall_recovery(row, gold):
    """Count immediate evidence gains on completed traces with an observed stall."""
    trace = row.get("iteration_trace", [])
    resolved = next((step for step in trace if step.get("stall_action") in ("explore", "verified", *REWRITE_STALL_POLICIES)
                     or step.get("no_new_evidence")), None)
    if resolved:
        iteration = resolved["iteration"]
        added = resolved["new_evidence_ids"]
    elif row.get("stall") and trace:
        iteration = row["stall"]["detected_at_iteration"]
        added = []
    else:
        return {}
    prior = set(trace[iteration - 2]["accumulated_evidence_ids"])
    additions = set(added)
    verification = stall_verification(row) or {}
    shortlist = set(verification.get("candidate_evidence_ids", []))
    missing = recovered = shortlisted = 0
    for matches in hop_phrase_locations(row, gold):
        if not matches & prior:
            missing += 1
            recovered += bool(matches & additions)
            shortlisted += bool(matches & shortlist)
    return {"first_stalls": 1, "first_stalls_with_new_evidence": int(bool(added)),
            "first_stalls_with_hop_phrase_gain": int(bool(recovered)),
            "first_stall_added_sentences": len(added), "first_stall_missing_hop_phrases": missing,
            "first_stall_recovered_hop_phrases": recovered,
            "verification_shortlist_hop_phrases": shortlisted}


def followup_recovery(row, gold):
    """Score pre-selection retrieval given the evidence available before each query."""
    counts = Counter()
    steps = list(row.get("iteration_trace", []))
    if terminal := row.get("stall"):
        steps.append(terminal)
    locations = list(hop_phrase_locations(row, gold))
    previous = set()
    previous_pass_met_gate = False
    for iteration, step in enumerate(steps, start=1):
        retrieved = set(step["retrieved_evidence_ids"])
        if iteration > 1:
            missing = [ids for ids in locations if not ids & previous]
            if missing:
                hit = any(ids & retrieved for ids in missing)
                counts["followup_queries_with_missing_phrase"] += 1
                counts["followup_queries_with_phrase_hit"] += hit
                if previous_pass_met_gate:
                    counts["post_gate_queries_with_missing_phrase"] += 1
                    counts["post_gate_queries_with_phrase_hit"] += hit
            previous_pass_met_gate = len(retrieved - previous) >= FOLLOWUP_SELECTION_MIN_HITS
            counts["followup_gate_passes"] += previous_pass_met_gate
        previous = set(step.get("accumulated_evidence_ids", previous))
    return counts


def summarize_run(name, run_dir, gold):
    overall = json.loads((run_dir / "reports/scored/summary.json").read_text(encoding="utf-8"))["overall"]
    stop_reasons = Counter()
    rewrite_outcomes = Counter()
    verification_outcomes = Counter()
    verification_tokens = []
    recovery_fields = ("first_stalls", "first_stalls_with_new_evidence", "first_stalls_with_hop_phrase_gain",
                       "first_stall_added_sentences", "first_stall_missing_hop_phrases",
                       "first_stall_recovered_hop_phrases", "verification_shortlist_hop_phrases")
    counts = Counter({field: 0 for field in (*recovery_fields, *FOLLOWUP_METRICS)})
    for row in read_jsonl(run_dir / "predictions.jsonl"):
        counts["n"] += 1
        counts["abstentions"] += row["predicted_answer"] == "" and not row.get("error")
        counts["errors"] += bool(row.get("error"))
        passes = row.get("explore_passes", 0)
        counts["explore_passes"] += passes
        counts["samples_explored"] += passes > 0
        stop_reasons[row["stop_reason"]] += 1
        if attempt := row.get("stall_rewrite"):
            rewrite_outcomes[attempt["outcome"]] += 1
        for verification in (stall_verification(row), *row.get("followup_selections", [])):
            if not verification or "controller_call_index" not in verification:
                continue
            verification_outcomes[verification["outcome"]] += 1
            counts["followup_verifier_fallbacks"] += bool(verification.get("fallback_evidence_ids"))
            calls = row["controller_calls"]
            index = verification["controller_call_index"]
            call = calls[index] if index < len(calls) else {}
            verification_tokens.append(sum_known(call.get("input_tokens"), call.get("output_tokens")))
        if not row.get("error"):
            counts.update(first_stall_recovery(row, gold[row["id"]]))
            if name in ("stop", *FOLLOWUP_SELECTION_POLICIES):
                counts.update(followup_recovery(row, gold[row["id"]]))
    n = counts.pop("n")
    total_verification_tokens = sum_known(*verification_tokens)
    return {"run": name, "n": n, **{k: overall.get(k) for k in METRICS},
            "questions_with_total_llm_tokens": overall["metric_counts"]["total_llm_tokens"],
            "abstention_rate": counts.pop("abstentions") / n,
            "mean_explore_passes": counts.pop("explore_passes") / n, **counts,
            "rewrite_attempts": sum(rewrite_outcomes.values()), "rewrite_outcomes": dict(rewrite_outcomes),
            "verification_attempts": sum(verification_outcomes.values()),
            "verification_outcomes": dict(verification_outcomes),
            "verification_llm_tokens_per_question": (
                total_verification_tokens / n if total_verification_tokens is not None else None),
            "stop_reasons": dict(stop_reasons), "run_dir": str(run_dir)}


def write_summary(results, output_root):
    output_root = Path(output_root)
    (output_root / "sweep_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = [k for k in results[0] if k not in ("stop_reasons", "rewrite_outcomes", "verification_outcomes", "run_dir")]
    with (output_root / "sweep_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    header = f"{'run':16}{'EM':>7}{'F1':>7}{'ratio':>7}{'gold%':>7}{'abst%':>7}{'iters':>7}{'tok':>7}{'expl':>6}"
    print(header)
    for r in results:
        print(f"{r['run']:16}{100 * r['answer_em']:7.2f}{100 * r['answer_f1']:7.2f}{r['compression_ratio']:7.3f}"
              f"{100 * r['all_support_recovered']:7.1f}{100 * r['abstention_rate']:7.1f}{r['iterations']:7.2f}"
              f"{(r['total_llm_tokens'] or 0):7.0f}{r['samples_explored']:6d}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="calibration", choices=("smoke", "calibration", "evaluation"))
    parser.add_argument("--data-dir", default=str(ROOT / "data/benchmark"))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    for name in args.runs:
        condition_args(name)  # validate every name before any GPU work
    gold = {row["id"]: row for row in read_jsonl(Path(args.data_dir) / args.split / "gold.jsonl")}
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.runs:
        run_dir = run_condition(name, args.config, args.split, args.data_dir, args.output_root, args.limit)
        results.append(summarize_run(name, run_dir, gold))
    write_summary(results, args.output_root)
    return results


if __name__ == "__main__":
    main()
