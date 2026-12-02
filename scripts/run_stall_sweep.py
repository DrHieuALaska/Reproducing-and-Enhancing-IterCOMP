"""Run and compare stall-aware conditions on one split (cloud GPU for real models).

Each condition runs compression + reader (scripts/run_experiment.py --stage both)
in its own directory, then CPU scoring (scripts/evaluate_run.py). Finished runs
are skipped and interrupted ones resumed, so rerunning the identical command is
safe. A summary table is written to <output-root>/sweep_summary.{json,csv}.

Conditions (names for --runs):
  baseline       stall_policy=none (original algorithm)
  stop           stall_policy=stop (phase 1)
  explore_m<k>   stall_policy=explore, explore_top_m=k (phase 2), e.g. explore_m2
  control_k<p>   stall_policy=none with percentile p (matched-ratio control), e.g. control_k87.5

Example (Kaggle, after building the resolved config in the notebook):
  python scripts/run_stall_sweep.py --config /kaggle/working/stall_explore.yaml \
      --split calibration --output-root /kaggle/working/stall_sweep \
      --runs explore_m1 explore_m2 explore_m3

With configs/mock_synthetic.yaml it runs on CPU for software tests only.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

METRICS = ("answer_em", "answer_f1", "support_f1", "all_support_recovered", "compression_ratio",
           "iterations", "llm_calls", "total_llm_tokens", "compressed_context_tokens", "compression_seconds")


def condition_args(name):
    """CLI overrides for a named condition."""
    if name == "baseline":
        return ["--stall-policy", "none"]
    if name == "stop":
        return ["--stall-policy", "stop"]
    match = re.fullmatch(r"explore_m(\d+)", name)
    if match and int(match.group(1)) >= 1:
        return ["--stall-policy", "explore", "--explore-top-m", match.group(1)]
    match = re.fullmatch(r"control_k(\d+(?:\.\d+)?)", name)
    if match and 0 <= float(match.group(1)) <= 100:
        return ["--stall-policy", "none", "--percentile", match.group(1)]
    raise ValueError(f"Unknown condition {name!r}; use baseline, stop, explore_m<k> or control_k<p>")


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
            raise FileExistsError(f"{reports} exists without a summary; remove it and rerun to rescore")
        cmd = [sys.executable, str(ROOT / "scripts/evaluate_run.py"), "--gold", str(gold),
               "--predictions", str(run_dir / "predictions.jsonl"), "--out", str(reports)]
        if limit is not None:
            cmd.append("--allow-partial")
        subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return run_dir


def summarize_run(name, run_dir):
    overall = json.loads((run_dir / "reports/scored/summary.json").read_text(encoding="utf-8"))["overall"]
    rows = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    stop_reasons = {}
    for row in rows:
        stop_reasons[row["stop_reason"]] = stop_reasons.get(row["stop_reason"], 0) + 1
    explored = [row.get("explore_passes", 0) for row in rows]
    result = {"run": name, "n": len(rows), **{k: overall.get(k) for k in METRICS},
              "abstention_rate": sum(r["predicted_answer"] == "" and not r.get("error") for r in rows) / len(rows),
              "errors": sum(bool(r.get("error")) for r in rows),
              "mean_explore_passes": sum(explored) / len(rows),
              "samples_explored": sum(e > 0 for e in explored),
              "stop_reasons": stop_reasons, "run_dir": str(run_dir)}
    return result


def write_summary(results, output_root):
    output_root = Path(output_root)
    (output_root / "sweep_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = [k for k in results[0] if k not in ("stop_reasons", "run_dir")]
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
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.runs:
        run_dir = run_condition(name, args.config, args.split, args.data_dir, args.output_root, args.limit)
        results.append(summarize_run(name, run_dir))
    write_summary(results, args.output_root)
    return results


if __name__ == "__main__":
    main()
