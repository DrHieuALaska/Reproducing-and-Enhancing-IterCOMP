"""Score paired Vietnamese QA runs, prepare blinded audits, and compare transfer."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from itercomp.config import canonical_hash, compression_settings, load_config
from itercomp.dataset import read_jsonl
from itercomp.prompt_builder import load_prompts, prompt_hashes
from itercomp.serialization import atomic_json, file_hash
from vi_benchmark.data import RELEASE_COUNTS, SEED, bundle_indices, indexed, verify_manifest, write_jsonl
from vi_benchmark.metrics import (
    BOOLEAN_EQUIVALENTS, bootstrap_interval, mean, paired_compare, score_row, summarize,
)

ARM_ARGUMENTS = ("raw", "baseline", "oracle", "retrieved_gold")
QWEN_CONFIGS = {"qwen-ablation": "itercomp_vi_qwen_ablation.yaml",
                "qwen-ablation-vi-prompt": "itercomp_vi_qwen_ablation_vi_prompt.yaml"}
ADAPTED_CONFIGS = {
    ("vimqa", "qwen-vi-v2"): "vi_v2/itercomp_vimqa_qwen_vi_v2.yaml",
    ("vixstory", "qwen-vi-v2"): "vi_v2/itercomp_vixstory_qwen_vi_v2.yaml",
}
TRACKS = ("transfer", "vi-prompt", *QWEN_CONFIGS, "qwen-vi-v2")
LOCK_FIELDS = ("dataset", "track", "reader_cap", "context", "context_tokenizer",
               "reader_prompt_sha256", "controller_prompt_sha256", "retriever")


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arm_contract(dataset, arm):
    if arm == "oracle":
        return ("oracle", "inputs.jsonl") if dataset == "vimqa" else ("raw", "full_gold_inputs.jsonl")
    if arm == "retrieved_gold":
        return "raw", "retrieved_gold_inputs.jsonl"
    return ("itercomp" if arm == "baseline" else "raw"), "inputs.jsonl"


def load_arm(path, manifest, arm):
    meta = json_file(path.parent / "run_metadata.json")
    identity = meta["identity"]
    method, input_name = arm_contract(manifest["dataset"], arm)
    if (identity["stage"] != "read" or identity["method"] != method or not meta["selected_subset_complete"]
            or meta["status"] not in {"complete", "partial"} or identity["dataset_count"] != manifest["count"]
            or identity["dataset_sha256"] != manifest["sha256"].get(input_name)):
        raise ValueError(f"Unexpected input, method, or incomplete reader arm: {arm}")
    if meta["output_sha256"] != file_hash(path):
        raise ValueError(f"Prediction checksum mismatch: {path}")
    return meta


def checked_rows(path, identity, ids=None):
    stamp = canonical_hash(identity)
    seen = set()
    for row in read_jsonl(path):
        if row["id"] in seen or row["run_identity_sha256"] != stamp or row["method"] != identity["method"]:
            raise ValueError(f"Invalid or duplicate prediction: {path}/{row['id']}")
        seen.add(row["id"])
        if ids is None or row["id"] in ids:
            yield row
    if seen != set(identity["selected_ids"]):
        raise ValueError(f"Prediction ID coverage differs from metadata: {path}")


def load_matrix(args, manifest, ids=None):
    paths = {arm: getattr(args, arm) for arm in ARM_ARGUMENTS if getattr(args, arm)}
    if "retrieved_gold" in paths and manifest["dataset"] != "vixstory":
        raise ValueError("Retrieved Gold is a VixSTORY diagnostic")
    metadata = {arm: load_arm(path, manifest, arm) for arm, path in paths.items()}
    identities = {arm: meta["identity"] for arm, meta in metadata.items()}
    reference = identities["baseline"]
    if any(set(identity["selected_ids"]) != set(reference["selected_ids"]) for identity in identities.values()):
        raise ValueError("All paired arms need identical selected IDs")
    if ids is not None and set(reference["selected_ids"]) != set(ids):
        raise ValueError("Selected IDs do not match the requested frozen subset")
    for identity in identities.values():
        if any(identity[key] != reference[key] for key in (
                "reader", "reader_prompt_sha256", "reference_tokenizer", "reader_source_sha256")):
            raise ValueError("Paired arms must use the same reader, prompt, tokenizer, and source")
        for key in ("seed", "context"):
            if identity["compression_contract"]["settings"][key] != reference["compression_contract"]["settings"][key]:
                raise ValueError(f"Paired arms must share {key} settings")
    return paths, metadata, identities


def track_config_path(dataset, track):
    if (dataset, track) in ADAPTED_CONFIGS:
        return ROOT / "configs" / ADAPTED_CONFIGS[(dataset, track)]
    if track in QWEN_CONFIGS:
        return ROOT / "configs" / QWEN_CONFIGS[track]
    suffix = "_vi_prompt" if track == "vi-prompt" else ""
    return ROOT / "configs" / f"itercomp_{dataset}{suffix}.yaml"


def check_track(dataset, track, identity):
    settings = identity["compression_contract"]["settings"]
    reader = identity["reader"]
    if reader["backend"] == "mock" and settings["controller"]["backend"] == "mock":
        return True
    path = track_config_path(dataset, track)
    expected = load_config(path)
    prompts = prompt_hashes(load_prompts(expected))
    expected_contract = compression_settings(expected, "itercomp", prompts)
    if identity["reader_prompt_sha256"] != prompts["reader"] or settings["controller_prompt_sha256"] != prompts["controller"]:
        raise ValueError(f"Prompt hashes differ from the declared {track} configuration")
    allowed_caps = {64} if dataset == "vimqa" else (range(256, 513) if track == "qwen-vi-v2" else range(256, 385))
    if reader["max_new_tokens"] not in allowed_caps:
        raise ValueError("Reader output cap differs from the dataset's prescribed range")
    components = {"embedding": settings["embedding"], "controller": settings["controller"], "reader": reader}
    for name, actual in components.items():
        pinned = asdict(getattr(expected, name))
        runtime = {"device", "cache_dir", "local_files_only"}
        if name == "reader":
            runtime.add("max_new_tokens")
        if any(value != pinned[key] for key, value in actual.items() if key not in runtime):
            raise ValueError(f"{name} settings differ from the declared {track} configuration")
    if (settings["itercomp"] != expected_contract["itercomp"]
            or settings["decomposition"] != expected_contract["decomposition"]
            or settings["seed"] != expected.seed
            or identity["reference_tokenizer"] != asdict(expected.reference_tokenizer)):
        raise ValueError("Algorithm, segmentation, seed, or reference tokenizer differs from the frozen contract")
    allowed_context = dict(expected_contract["context"])
    if dataset == "vixstory" and track != "qwen-vi-v2":
        allowed_context["include_titles"] = settings["context"]["include_titles"]
    if settings["context"] != allowed_context:
        raise ValueError("Context formatting differs from the dataset contract")
    return False


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def within_dataset_axes(arms, comparisons, strata):
    baseline, raw, oracle = (arms[arm] for arm in ("baseline", "raw", "oracle"))
    delta = comparisons["baseline_minus_raw"]["answer_f1"]
    cost_ratio = None
    if baseline["total_llm_tokens_n"] == raw["total_llm_tokens_n"] == baseline["n"]:
        cost_ratio = ratio(baseline["total_llm_tokens"], raw["total_llm_tokens"])
    return {
        "compression_gain": {"delta_f1": delta["delta"], "paired_ci95": delta["paired_ci95"],
                             "pooled_context_retention": baseline["pooled_context_retention"],
                             "non_boolean": _non_boolean(strata),
                             "abstention_by_arm": {arm: arms[arm]["abstained"] for arm in ("raw", "baseline", "oracle")}},
        "oracle_recovery": {"baseline_over_oracle": ratio(baseline["answer_f1"], oracle["answer_f1"]),
                            "oracle_minus_baseline_f1": comparisons["oracle_minus_baseline"]["answer_f1"]["delta"],
                            "retrieved_gold_decomposition": {
                                key: comparisons[key]["answer_f1"] for key in
                                ("oracle_minus_retrieved_gold", "retrieved_gold_minus_baseline")
                                if key in comparisons}},
        "token_economy": {"baseline_over_raw_llm_tokens": cost_ratio},
        "stall": {key: baseline[key] for key in ("no_progress_rate", "iterations", "controller_calls_saved_vs_cap")},
        "hop_and_failure": {"hop_level": _hop_rows(strata.get("hop_level", {})),
                            "labeled_paragraphs": _hop_rows(strata.get("labeled_paragraphs", {})),
                            "parse_error_rate": baseline["parse_error"],
                            "english_followup_rate": baseline["english_followup_rate"],
                            "abstention_rate": baseline["abstained"], "failure_modes": baseline["failure_modes"]},
    }


def _non_boolean(strata):
    rows = strata.get("canonical_boolean", {}).get("false")
    if rows is None:
        return None
    return rows["comparisons"]["baseline_minus_raw"]["answer_f1"] | {
        "pooled_context_retention": rows["arms"]["baseline"]["pooled_context_retention"]}


def _hop_rows(groups):
    return {group: {"n": row["arms"]["baseline"]["n"], "baseline_f1": row["arms"]["baseline"]["answer_f1"],
                    "delta_f1_vs_raw": row["comparisons"]["baseline_minus_raw"]["answer_f1"]["delta"]}
            for group, row in groups.items()}


def pilot_probes(arms, axes):
    baseline, oracle = arms["baseline"], arms["oracle"]
    token_ratio = axes["token_economy"]["baseline_over_raw_llm_tokens"]
    stall_rate = baseline["no_progress_rate"]
    immediate_stall_rate = baseline["pass_two_immediate_stall_rate"]
    return {
        "segmentation_and_scoring": {key: baseline.get(key) for key in (
            "encoder_truncations", "pass_one_support_recall", "followup_gold_added",
            "replay_dense_only_support_recall", "replay_hybrid_support_recall",
            "gold_passage_char_coverage", "header_char_share")},
        "controller_json": {"parse_error_rate": baseline["parse_error"],
                            "format_warning_rate_per_call": baseline["format_warning_rate_per_call"],
                            "passes_target": baseline["parse_error"] < 0.03,
                            "severe": baseline["parse_error"] > 0.05},
        "followup_language": {"languages": baseline["followup_languages"],
                              "english_rate": baseline["english_followup_rate"], "manual_review_required": True,
                              "severe": (baseline["english_followup_rate"] or 0) > 0.20},
        "stall": {
            "within_target_band": 0.40 <= stall_rate <= 0.75,
            "immediate_stall_severe": immediate_stall_rate is not None and immediate_stall_rate > 0.90,
            **{key: baseline[key] for key in ("no_progress_rate", "pass_two_immediate_stall_rate",
                                             "stall_by_evidence", "pass_one_answerable_incomplete",
                                             "controller_calls_saved_vs_cap")}},
        "reader": {arm: {key: row.get(key) for key in ("exact_sentinel_rate", "refusal_phrase_rate",
                                                       "sentinel_variant_rate", "output_cap_hit",
                                                       "reader_language_counts", "abstained",
                                                       "refusal_zeroed_f1", "punct_spaced_f1")}
                   for arm, row in arms.items()} | {"oracle_abstention_severe": (oracle["abstained"] or 0) > 0.85},
        "token_economy": {"baseline_over_raw": token_ratio, "severe": token_ratio is not None and token_ratio > 1.5},
    }


def evaluate(args):
    manifest = verify_manifest(args.bundle)
    dataset = manifest["dataset"]
    gold, sidecar = bundle_indices(args.bundle, dataset)
    ids = json_file(args.bundle / f"{args.subset}_ids.json") if args.subset else list(gold)
    paths, metadata, identities = load_matrix(args, manifest, ids)
    identity = identities["baseline"]
    synthetic = check_track(dataset, args.track, identity)
    algorithm = identity["compression_contract"]["settings"]["itercomp"]
    cap = identity["reader"]["max_new_tokens"]
    tokenizer = identity["reference_tokenizer"]
    if tokenizer["model_id"]:
        token_fields = "reference_raw_context_tokens", "reference_compressed_context_tokens"
    else:
        reader = identity["reader"]
        tokenizer = {"model_id": reader["tokenizer_id"] or reader["model_id"],
                     "revision": reader["tokenizer_revision"] or reader["revision"], "synthetic": synthetic}
        token_fields = "raw_context_tokens", "compressed_context_tokens"
    signature = {"dataset": dataset, "track": args.track, "reader_cap": cap, "context_tokenizer": tokenizer,
                 "context": identity["compression_contract"]["settings"]["context"],
                 "reader_prompt_sha256": identity["reader_prompt_sha256"],
                 "controller_prompt_sha256": identity["compression_contract"]["settings"]["controller_prompt_sha256"],
                 "retriever": manifest.get("retriever")}
    if manifest["split"] == "test" and not synthetic:
        if not args.pilot_lock:
            raise ValueError("Held-out scoring requires a reviewed validation pilot lock")
        lock = json_file(args.pilot_lock)
        if lock["configuration"] != signature or args.bootstrap_reps != 10000:
            raise ValueError("Held-out runs must match the pilot lock and use 10,000 bootstrap resamples")
        if lock["validation_bundle_sha256"] != manifest["validation_bundle_sha256"]:
            raise ValueError("Held-out bundle references a different validation bundle")

    selected = {}
    raw_token_rows = {}
    for arm, path in paths.items():
        scores = {}
        for row in checked_rows(path, identities[arm]):
            rid = row["id"]
            if arm == "raw":
                raw_token_rows[rid] = {token_fields[0]: row.get(token_fields[0])}
            elif arm == "baseline" or (arm == "oracle" and dataset == "vimqa"):
                counts = row.get(token_fields[0]), raw_token_rows[rid][token_fields[0]]
                if None not in counts and counts[0] != counts[1]:
                    raise ValueError(f"Mismatched raw context token accounting: {arm}/{rid}")
            scores[rid] = score_row(dataset, arm, row, raw_token_rows[rid], gold[rid], sidecar[rid],
                                    cap, algorithm, token_fields)
        selected[arm] = scores

    def arm_reports(group):
        rows = {arm: [by_id[rid] for rid in group] for arm, by_id in selected.items()}
        return {arm: summarize(data, algorithm["max_iterations"] if arm == "baseline" else None)
                for arm, data in rows.items()}

    def compare_group(group):
        memberships = ([[tuple(gold[rid]["exact_gold_title_set"])] for rid in group] if dataset == "vimqa"
                       else [gold[rid]["document_prefixes"] for rid in group])
        pairs = [("raw", "baseline"), ("baseline", "oracle")]
        if "retrieved_gold" in selected:
            pairs += [("retrieved_gold", "oracle"), ("baseline", "retrieved_gold")]
        return {f"{right}_minus_{left}": paired_compare(
            [selected[left][rid] for rid in group], [selected[right][rid] for rid in group],
            dataset, memberships, args.bootstrap_reps, SEED) for left, right in pairs}

    arms = arm_reports(ids)
    comparisons = compare_group(ids)
    strata = {}
    keys = ("canonical_boolean", "labeled_paragraphs", "length_band") if dataset == "vimqa" else (
        "hop_level", "linked_passages", "scope", "pool_coverage")
    for key in keys:
        groups = defaultdict(list)
        for rid in ids:
            label = selected["baseline"][rid][key]
            groups[str(label).lower()].append(rid)
        strata[key] = {label: {"arms": arm_reports(group), "comparisons": compare_group(group)}
                       for label, group in sorted(groups.items())}
    axes = within_dataset_axes(arms, comparisons, strata)
    retention = arms["baseline"]["pooled_context_retention"]
    lo, hi = comparisons["baseline_minus_raw"]["answer_f1"]["paired_ci95"]
    if manifest["split"] != "test" or synthetic:
        decision = "diagnostic_only"
    elif arms["baseline"]["pooled_context_retention_n"] != len(ids) or retention is None:
        decision = "inconclusive_missing_token_telemetry"
    elif retention > 0.50:
        decision = "retention_target_missed"
    elif lo > -0.02:
        decision = "meets_threshold"
    elif hi < -0.02:
        decision = "below_margin"
    else:
        decision = "inconclusive"

    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "per_question.jsonl", [
        {"id": rid, "arms": {arm: rows[rid] for arm, rows in selected.items()},
         "baseline_minus_raw_f1": selected["baseline"][rid]["answer_f1"] - selected["raw"][rid]["answer_f1"],
         "oracle_minus_baseline_f1": selected["oracle"][rid]["answer_f1"] - selected["baseline"][rid]["answer_f1"]}
        for rid in ids])
    report = {**signature, "split": manifest["split"], "subset": args.subset,
              "synthetic": synthetic, "n": len(ids), "bundle_sha256": file_hash(args.bundle / "manifest.json"),
              "pilot_lock_sha256": file_hash(args.pilot_lock) if args.pilot_lock else None,
              "predictions_sha256": {arm: meta["output_sha256"] for arm, meta in metadata.items()},
              "oracle_arm": "Full Gold Oracle" if dataset == "vixstory" else "Oracle",
              "boolean_equivalents": BOOLEAN_EQUIVALENTS if dataset == "vimqa" else None,
              "bootstrap": {"reps": args.bootstrap_reps, "seed": SEED, "cluster": "exact_gold_title_set" if dataset == "vimqa"
                            else "document_prefix (overlapping memberships, average weight per question)"},
              "success_criterion": {"decision": decision, "f1_margin": -0.02, "retention_ceiling": 0.50},
              "arms": arms, "comparisons": comparisons, "strata": strata, "cross_benchmark_axes": axes,
              "per_question_sha256": file_hash(args.output / "per_question.jsonl")}
    if manifest["split"] == "validation":
        report["pilot_probes"] = pilot_probes(arms, axes)
    atomic_json(args.output / "report.json", report)
    print(args.output / "report.json")


def lock_pilot(args):
    transfer = json_file(args.transfer_report)
    chosen = json_file(args.selected_report) if args.selected_report else transfer
    for report in (transfer, chosen):
        if (report["split"] != "validation" or report["synthetic"] or report["n"] < 60
                or report["dataset"] != transfer["dataset"] or report["subset"] == "dry_run"):
            raise ValueError("Pilot lock requires matched non-synthetic validation reports with at least 60 rows")
    if transfer["track"] != "transfer" or chosen["bundle_sha256"] != transfer["bundle_sha256"]:
        raise ValueError("Preserve the Track 1 pilot and use the same frozen validation bundle")
    if chosen["n"] != transfer["n"] or chosen["subset"] != transfer["subset"]:
        raise ValueError("The selected configuration must be reviewed on the same validation IDs")
    atomic_json(args.output, {"configuration": {key: chosen[key] for key in LOCK_FIELDS},
                              "validation_bundle_sha256": chosen["bundle_sha256"],
                              "transfer_report_sha256": file_hash(args.transfer_report),
                              "selected_report_sha256": file_hash(args.selected_report or args.transfer_report),
                              "review": args.review})


def audit_export(args):
    manifest = verify_manifest(args.bundle)
    if (manifest["dataset"], manifest["split"]) != ("vixstory", "test"):
        raise ValueError("The blinded audit uses the predeclared VixSTORY test subset")
    ids = set(json_file(args.bundle / "audit_ids.json"))
    paths, metadata, identities = load_matrix(args, manifest)
    gold = indexed(read_jsonl(args.bundle / "gold.jsonl"))
    references = {row["id"]: row for row in read_jsonl(args.bundle / "full_gold_inputs.jsonl") if row["id"] in ids}
    cases = []
    for arm, path in paths.items():
        predictions = indexed(checked_rows(path, identities[arm], ids))
        if predictions.keys() != ids:
            raise ValueError(f"Audit sample is missing predictions in {arm}")
        for rid in sorted(predictions):
            cases.append((rid, arm, predictions[rid]))
    rng = random.Random(SEED)
    rng.shuffle(cases)
    packet, key = [], {}
    for index, (rid, arm, row) in enumerate(cases, 1):
        code = f"A{index:04d}"
        packet.append({"audit_id": code, "question": row["question"], "reference_answer": gold[rid]["answer"],
                       "reference_evidence": references[rid]["paragraphs"],
                       "candidate_answer": row["reader_raw_response"] or "",
                       "institution_attribution": None, "numerical_values_and_dates": None,
                       "multi_part_completeness": None, "overall_correct": None, "notes": ""})
        key[code] = {"id": rid, "arm": arm, "hop_level": gold[rid]["hop_level"], "scope": gold[rid]["scope"]}
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "blinded.jsonl", packet)
    atomic_json(args.output / "private_key.json", {"cases": key, "bundle_sha256": file_hash(args.bundle / "manifest.json"),
                "predictions_sha256": {arm: meta["output_sha256"] for arm, meta in metadata.items()}})


def audit_aggregate(args):
    key = json_file(args.key)
    scores = indexed(read_jsonl(args.ratings), "audit_id")
    if key["cases"].keys() != scores.keys():
        raise ValueError("Audit ratings must cover every blinded candidate exactly once")
    dimensions = ("institution_attribution", "numerical_values_and_dates", "multi_part_completeness", "overall_correct")
    arms = defaultdict(list)
    for code, case in key["cases"].items():
        labels = {name: scores[code][name] for name in dimensions}
        if not isinstance(labels["overall_correct"], bool) or any(
                value is not None and not isinstance(value, bool) for value in labels.values()):
            raise ValueError(f"Use JSON true/false for overall correctness and true/false/null for dimensions: {code}")
        arms[case["arm"]].append({"id": case["id"], "hop_level": case["hop_level"], "scope": case["scope"], **labels})

    def totals(rows):
        return {key: {"rate": mean(row[key] for row in rows), "n": sum(row[key] is not None for row in rows)}
                for key in dimensions}

    summary = {arm: {"overall": totals(rows),
                     "by_hop": {str(hop): totals([row for row in rows if row["hop_level"] == hop]) for hop in range(1, 6)},
                     "by_scope": {scope: totals([row for row in rows if row["scope"] == scope])
                                  for scope in ("within", "cross")}}
               for arm, rows in arms.items()}
    left = {row["id"]: row["overall_correct"] for row in arms["raw"]}
    right = {row["id"]: row["overall_correct"] for row in arms["baseline"]}
    deltas = [float(right[rid]) - float(left[rid]) for rid in sorted(left)]
    atomic_json(args.output, {"bundle_sha256": key["bundle_sha256"], "predictions_sha256": key["predictions_sha256"],
                              "ratings_sha256": file_hash(args.ratings), "n": len(left), "arms": summary,
                              "baseline_minus_raw_correctness": {"delta": mean(deltas),
                                                                    "paired_ci95": bootstrap_interval(deltas, 10000, SEED)}})


def compare_benchmarks(args):
    results = {"comparison_scope": args.mode}
    for name, path in (("vimqa", args.vimqa_report), ("vixstory", args.vixstory_report)):
        count = RELEASE_COUNTS[name]["test"]
        report = json_file(path)
        if (report["dataset"], report["split"], report["synthetic"]) != (name, "test", False):
            raise ValueError(f"Expected a non-synthetic official {name} test report")
        track, subset, n = (report[key] for key in ("track", "subset", "n"))
        full_split = subset is None and n == count
        priority_slice = name == "vixstory" and subset == "priority" and 600 <= n < count
        if args.mode == "primary" and (track != "transfer" or not full_split):
            raise ValueError(f"Primary comparison requires the complete {name} Track 1 report. "
                             "Use --mode diagnostic for adaptations or the VixSTORY priority slice.")
        if track not in TRACKS or not (full_split or priority_slice):
            raise ValueError(f"Expected an official {name} full-test report or a preregistered VixSTORY priority report")
        results[name] = {"n": n, "official_n": count, "track": track, "subset": subset,
                         "pilot_lock_sha256": report["pilot_lock_sha256"], **report["cross_benchmark_axes"]}
        if name == "vixstory" and args.vixstory_audit:
            audit = json_file(args.vixstory_audit)
            if any(audit[key] != report[key] for key in ("bundle_sha256", "predictions_sha256")):
                raise ValueError("Blinded audit belongs to a different benchmark matrix")
            results[name]["compression_gain"]["blinded_audit"] = audit["baseline_minus_raw_correctness"] | {"n": audit["n"]}
    results["musique_ans"] = {
        "n": 2417, "split": "dev", "reader_prompt": "original",
        "compression_gain": {"delta_f1": 0.1117, "paired_ci95": None, "pooled_context_retention": 419.35 / 2267.39,
                             "abstention_by_arm": {"raw": 2041 / 2417, "baseline": 1469 / 2417, "oracle": 924 / 2417}},
        "oracle_recovery": {"baseline_over_oracle": 17.80 / 39.26, "oracle_minus_baseline_f1": 0.2146},
        "token_economy": {"baseline_over_raw_llm_tokens": 2218.17 / 2341.26},
        "stall": {"no_progress_rate": 1777 / 2417, "iterations": 2.4567645841952834,
                  "controller_calls_saved_vs_cap": 1 - 2.4567645841952834 / 5,
                  "controller_calls_saved_vs_original": 1 - 2.4567645841952834 / 4.237070748862226},
        "hop_and_failure": {"hop_level": {str(hop): {"baseline_f1": f1} for hop, f1 in
                                        ((2, 0.2338), (3, 0.1381), (4, 0.0806))},
                            "parse_error_rate": 2 / 2417, "abstention_rate": 1469 / 2417,
                            "english_followup_rate": None, "failure_modes": None},
    }
    atomic_json(args.output, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="Evaluate a matched set of staged reader outputs")
    export = commands.add_parser("audit-export", help="Export a blinded VixSTORY audit packet and private key")
    aggregate = commands.add_parser("audit-aggregate", help="Score completed human ratings")
    lock = commands.add_parser("lock-pilot", help="Record the reviewed pilot decision before held-out execution")
    compare = commands.add_parser("compare-benchmarks", help="Compare normalized Vietnamese results with MuSiQue")
    for command in (score, export):
        command.add_argument("--bundle", type=Path, required=True)
        for arm in ARM_ARGUMENTS:
            command.add_argument(f"--{arm.replace('_', '-')}", type=Path, required=arm != "retrieved_gold")
    for command in (score, export, aggregate, lock, compare):
        command.add_argument("--output", type=Path, required=True)
    score.add_argument("--track", choices=TRACKS, default="transfer")
    score.add_argument("--subset", choices=("dry_run", "pilot", "priority"), help="Omit for the entire official split")
    score.add_argument("--bootstrap-reps", type=int, default=10000)
    score.add_argument("--pilot-lock", type=Path, help="Reviewed pilot lock, required for non-synthetic test scoring")
    lock.add_argument("--transfer-report", type=Path, required=True)
    lock.add_argument("--selected-report", type=Path, help="Omit to select the original-prompt pilot report")
    lock.add_argument("--review", required=True, help="Summarize the six probe checks and configuration choice")
    aggregate.add_argument("--key", type=Path, required=True)
    aggregate.add_argument("--ratings", type=Path, required=True)
    compare.add_argument("--vimqa-report", type=Path, required=True)
    compare.add_argument("--vixstory-report", type=Path, required=True)
    compare.add_argument("--vixstory-audit", type=Path)
    compare.add_argument("--mode", choices=("primary", "diagnostic"), default="primary",
                         help="Diagnostic mode labels adapted tracks and the preregistered VixSTORY priority slice")
    args = parser.parse_args()
    if args.command == "score" and args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be positive")
    actions = {"score": evaluate, "audit-export": audit_export, "audit-aggregate": audit_aggregate, "lock-pilot": lock_pilot,
               "compare-benchmarks": compare_benchmarks}
    actions[args.command](args)


if __name__ == "__main__":
    main()
