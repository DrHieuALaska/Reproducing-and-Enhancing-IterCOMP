"""Re-send repeated controller prompts from a saved IterCOMP run, several times.

Question tested: when the controller receives exactly the same prompt again
(a stalled iteration: no new evidence, so the context is unchanged), can a
later repeat, such as the 3rd, produce a different reply?

The saved run already contains repeats, but only consecutively inside one
process. This script re-sends every selected repeated prompt ``--repeats``
times in a NEW process (optionally on another GPU via --controller-device) and
compares each reply with:

* the reply saved by the original run (cross-session reproducibility), and
* the first reply of this run (does a later call in the same process differ?).

Differences are reported per call index (1st, 2nd, 3rd ... repeat), both as
exact text and as the parsed decision (label + follow-up question), because
only a changed decision can change what the compression loop does next.

Real models: cloud GPU only, for example on Kaggle:

    python scripts/check_repeat_determinism.py \
        --compression-results /kaggle/input/<archive>/compression_results.jsonl \
        --config configs/itercomp_llama_mistral.yaml \
        --output-dir /kaggle/working/repeat_check --max-prompts 100 --repeats 5

Add --resume to continue an interrupted run with the identical command. With
configs/mock_synthetic.yaml it runs on CPU for software tests only; scripted
mock replies are never evidence.

This file deliberately lives outside src/itercomp: the compression contract
hashes every module there, so adding one would invalidate saved artifacts.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from itercomp.backends import create_backend  # noqa: E402
from itercomp.backends.base import GenerationFailure  # noqa: E402
from itercomp.config import load_config  # noqa: E402
from itercomp.controller import parse_judgment  # noqa: E402
from itercomp.prompt_builder import load_prompts, messages, prompt_hashes  # noqa: E402
from itercomp.serialization import append_jsonl, atomic_json, file_hash, recover_jsonl, utc_now  # noqa: E402
from itercomp.telemetry import environment_info, release_memory  # noqa: E402

RESULTS = "results.jsonl"
SELECTION = "selection.json"
SUMMARY = "summary.json"
METADATA = "run_metadata.json"


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_repeated_prompts(path):
    """Group each sample's trace by exact controller context.

    A context seen at two or more iterations of one sample is a repeated
    prompt: the template, original question and context are all identical.
    Failed samples and samples without a successful trace are skipped.
    """
    units = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            trace = row.get("iteration_trace")
            if row.get("error") or not trace:
                continue
            by_context = {}
            for step in trace:
                calls = step.get("controller_calls") or []
                if not calls:
                    raise ValueError(f"{row['id']} iteration {step['iteration']} has no saved controller call")
                entry = by_context.setdefault(step["controller_context"], {"iterations": [], "responses": []})
                entry["iterations"].append(step["iteration"])
                entry["responses"].append(calls[-1]["raw_response"])
            for context, entry in by_context.items():
                if len(entry["iterations"]) < 2:
                    continue
                units.append({
                    "id": f"{row['id']}#it{entry['iterations'][0]}",
                    "sample_id": row["id"],
                    "question": row["question"],
                    "context": context,
                    "context_sha256": sha256_text(context),
                    "original_iterations": entry["iterations"],
                    "original_occurrences": len(entry["iterations"]),
                    "saved_responses": entry["responses"],
                    "original_all_identical": len(set(entry["responses"])) == 1,
                })
    return units


def select_units(units, max_prompts, seed):
    """Stratify by how often the prompt repeated originally, round-robin."""
    if max_prompts is not None and max_prompts < 1:
        raise ValueError("--max-prompts must be positive")
    rng = random.Random(seed)
    groups = defaultdict(list)
    for unit in units:
        groups[unit["original_occurrences"]].append(unit)
    for key in groups:
        rng.shuffle(groups[key])
    selected, keys = [], sorted(groups)
    limit = len(units) if max_prompts is None else min(max_prompts, len(units))
    while len(selected) < limit:
        for key in keys:
            if groups[key] and len(selected) < limit:
                selected.append(groups[key].pop())
    return selected


def check_contract(compression_path, config, prompt_sha256):
    """Compare controller settings with the saved run's compression contract."""
    meta_path = Path(compression_path).parent / "run_metadata.json"
    if not meta_path.exists():
        return {"verified": False, "reason": f"{meta_path.name} not found next to the compression file",
                "mismatches": []}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    settings = meta["identity"]["compression_contract"]["settings"]
    mismatches = []
    if settings.get("controller_prompt_sha256") != prompt_sha256:
        mismatches.append("controller prompt template differs from the saved run")
    saved, current = settings.get("controller", {}), asdict(config.controller)
    # Device placement is the variable under test; everything else must match.
    for key in sorted(set(saved) | set(current)):
        if key not in ("device", "mock_responses") and saved.get(key) != current.get(key):
            mismatches.append(f"controller.{key}: saved={saved.get(key)!r} current={current.get(key)!r}")
    policy = settings.get("itercomp", {}).get("answerable_follow_up_policy")
    if policy is not None and policy != config.itercomp.answerable_follow_up_policy:
        mismatches.append("itercomp.answerable_follow_up_policy differs from the saved run")
    return {"verified": not mismatches, "mismatches": mismatches,
            "saved_controller_device": saved.get("device"), "current_controller_device": config.controller.device}


def decision(text, policy):
    """The part of a reply that drives the loop: label and follow-up."""
    try:
        judgment = parse_judgment(text, answerable_follow_up_policy=policy)
    except ValueError as exc:
        return {"parse_error": str(exc)}
    return {"answer": "answerable" if judgment.answerable else "unanswerable",
            "follow_up_question": judgment.follow_up_question}


def query_unit(backend, template, unit, repeats, policy):
    saved = unit["saved_responses"][0]
    saved_decision = decision(saved, policy)
    prompt = messages(template, unit["question"], unit["context"])
    backend.begin_sample()  # the pipeline also resets once per sample, not per call
    calls, first_text = [], None
    for index in range(1, repeats + 1):
        call = {"call": index}
        try:
            result = backend.generate(prompt)
        except GenerationFailure as exc:
            call.update(text=None, error=str(exc), input_tokens=exc.result.input_tokens,
                        latency_seconds=exc.result.latency_seconds)
            calls.append(call)
            continue
        if first_text is None:
            first_text = result.text
        current = decision(result.text, policy)
        call.update(text=result.text, error=None, input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens, latency_seconds=result.latency_seconds,
                    same_as_saved=result.text == saved, same_as_first_call=result.text == first_text,
                    decision=current, decision_same_as_saved=current == saved_decision)
        calls.append(call)
    ok = [c for c in calls if c["error"] is None]
    divergent = [c["call"] for c in ok if not c["same_as_saved"]]
    return {
        "id": unit["id"], "sample_id": unit["sample_id"], "context_sha256": unit["context_sha256"],
        "original_iterations": unit["original_iterations"],
        "original_occurrences": unit["original_occurrences"],
        "original_all_identical": unit["original_all_identical"],
        "saved_response": saved, "saved_decision": saved_decision,
        "calls": calls,
        "generation_failures": len(calls) - len(ok),
        "any_text_difference_vs_saved": bool(divergent),
        "any_variation_within_run": len({c["text"] for c in ok}) > 1,
        "any_decision_difference_vs_saved": any(not c["decision_same_as_saved"] for c in ok),
        "first_call_differing_from_saved": divergent[0] if divergent else None,
    }


def summarize(records, repeats):
    by_call = {str(i): {"n": 0, "differs_from_saved": 0, "differs_from_first_call": 0,
                        "decision_differs_from_saved": 0, "generation_failures": 0}
               for i in range(1, repeats + 1)}
    by_occ = defaultdict(lambda: {"prompts": 0, "prompts_with_text_difference_vs_saved": 0,
                                  "prompts_with_decision_difference_vs_saved": 0})
    for record in records:
        occ = by_occ[str(record["original_occurrences"])]
        occ["prompts"] += 1
        occ["prompts_with_text_difference_vs_saved"] += record["any_text_difference_vs_saved"]
        occ["prompts_with_decision_difference_vs_saved"] += record["any_decision_difference_vs_saved"]
        for call in record["calls"]:
            bucket = by_call[str(call["call"])]
            bucket["n"] += 1
            if call["error"] is not None:
                bucket["generation_failures"] += 1
                continue
            bucket["differs_from_saved"] += not call["same_as_saved"]
            bucket["differs_from_first_call"] += not call["same_as_first_call"]
            bucket["decision_differs_from_saved"] += not call["decision_same_as_saved"]
    calls = [c for r in records for c in r["calls"]]
    ok = [c for c in calls if c["error"] is None]
    counts = {
        "prompts": len(records),
        "repeats_per_prompt": repeats,
        "calls": len(calls),
        "generation_failures": len(calls) - len(ok),
        "calls_identical_to_saved": sum(c["same_as_saved"] for c in ok),
        "prompts_with_any_text_difference_vs_saved": sum(r["any_text_difference_vs_saved"] for r in records),
        "prompts_with_any_variation_within_run": sum(r["any_variation_within_run"] for r in records),
        "prompts_with_any_decision_difference_vs_saved": sum(r["any_decision_difference_vs_saved"] for r in records),
        "original_run_prompts_with_inconsistent_saved_replies": sum(not r["original_all_identical"] for r in records),
    }
    if not ok:
        verdict = "No successful calls; nothing can be concluded."
    elif counts["prompts_with_any_text_difference_vs_saved"] == 0 and counts["prompts_with_any_variation_within_run"] == 0:
        verdict = (f"All {len(ok)} replies are identical to the saved run and to the first call of this run. "
                   "No evidence that a later repeat (2nd, 3rd, ...) changes the reply.")
    else:
        verdict = ("Some replies differ. See by_call_index for which repeat diverged, and "
                   "decision_differs_from_saved for whether the loop's next step would change.")
    return {"counts": counts, "by_call_index": by_call,
            "by_original_occurrences": dict(sorted(by_occ.items())), "verdict": verdict}


def run(config, compression_path, output_dir, max_prompts=100, repeats=5, seed=42,
        resume=False, allow_config_mismatch=False):
    if repeats < 1:
        raise ValueError("--repeats must be positive")
    out = Path(output_dir)
    template = load_prompts(config)["controller"]
    prompt_sha256 = prompt_hashes({"controller": template})["controller"]
    contract = check_contract(compression_path, config, prompt_sha256)
    if contract["mismatches"] and not allow_config_mismatch:
        raise ValueError("Controller settings differ from the saved run; replies would not be comparable:\n  "
                         + "\n  ".join(contract["mismatches"]) + "\nPass --allow-config-mismatch to run anyway.")
    if not contract["verified"] and not contract["mismatches"]:
        print(f"WARNING: controller settings not verified against the saved run ({contract['reason']}). "
              "Copy run_metadata.json next to the compression file to enable the check.", flush=True)
    units = load_repeated_prompts(compression_path)
    if not units:
        raise ValueError("No repeated controller prompts found in the compression results")
    selected = select_units(units, max_prompts, seed)
    selection = {"compression_sha256": file_hash(compression_path), "seed": seed, "repeats": repeats,
                 "max_prompts": max_prompts, "ids": [u["id"] for u in selected]}
    if out.exists() and any(out.iterdir()):
        if not resume:
            raise FileExistsError(f"{out} is not empty; use a fresh directory or --resume")
        previous = json.loads((out / SELECTION).read_text(encoding="utf-8"))
        if previous != selection:
            raise ValueError("Resume requires the identical compression file, seed, repeats and prompt count")
    else:
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(out / SELECTION, selection)
    done = {r["id"] for r in recover_jsonl(out / RESULTS, repair=resume)}
    pending = [u for u in selected if u["id"] not in done]
    metadata = {"started_at": utc_now(), "compression_results": str(Path(compression_path).resolve()),
                "candidate_repeated_prompts": len(units), "selected_prompts": len(selected),
                "already_done": len(done), "controller": asdict(config.controller),
                "controller_prompt_sha256": prompt_sha256, "contract_check": contract,
                "environment": environment_info()}
    backend = None
    try:
        if pending:
            backend = create_backend(config.controller)
            backend.preflight()
            backend.prepare()
            metadata["controller_initialization"] = backend.initialization
        atomic_json(out / METADATA, metadata)
        policy = config.itercomp.answerable_follow_up_policy
        for number, unit in enumerate(pending, len(done) + 1):
            start = time.perf_counter()
            record = query_unit(backend, template, unit, repeats, policy)
            append_jsonl(out / RESULTS, record)
            print(f"{number}/{len(selected)} {unit['id']} (originally x{unit['original_occurrences']}): "
                  f"{'DIFFERENT' if record['any_text_difference_vs_saved'] or record['any_variation_within_run'] else 'identical'}"
                  f" [{time.perf_counter() - start:.1f}s]", flush=True)
    finally:
        if backend:
            backend.close()
            release_memory()
    records = recover_jsonl(out / RESULTS)
    summary = summarize(records, repeats)
    metadata["finished_at"] = utc_now()
    atomic_json(out / METADATA, metadata)
    atomic_json(out / SUMMARY, summary)
    print(json.dumps(summary["counts"], indent=2))
    print(summary["verdict"])
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compression-results", required=True)
    parser.add_argument("--config", default=str(ROOT / "configs/itercomp_llama_mistral.yaml"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=100,
                        help="stratified by original repeat count; default 100")
    parser.add_argument("--repeats", type=int, default=5, help="calls per prompt; default 5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--controller-device", help="e.g. cuda:1 to test another GPU")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-config-mismatch", action="store_true")
    args = parser.parse_args(argv)
    overrides = {"controller": {"device": args.controller_device}} if args.controller_device else None
    config = load_config(args.config, overrides)
    return run(config, args.compression_results, args.output_dir, args.max_prompts, args.repeats,
               args.seed, args.resume, args.allow_config_mismatch)


if __name__ == "__main__":
    main()
