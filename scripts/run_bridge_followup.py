"""Compare one bridge-grounded follow-up with a frozen calibration decision."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys
import unicodedata
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from benchmark import answer_scores
from itercomp.accumulation import EvidenceAccumulator
from itercomp.artifacts import source_hash
from itercomp.backends import create_backend
from itercomp.config import canonical_hash, config_from_dict, load_config
from itercomp.controller import _load_controller_json
from itercomp.dataset import load_inputs, read_jsonl
from itercomp.embedding import create_encoder
from itercomp.filtering import percentile_filter
from itercomp.prompt_builder import load_prompts, messages, render_segments
from itercomp.reader import Reader
from itercomp.relevance import score_evidence
from itercomp.schemas import EvidenceSegment
from itercomp.serialization import atomic_json, file_hash


CALIBRATION = ROOT / "data/benchmark/calibration"
BASELINE = "stop_with_titles"
BASELINE_CONFIG = ROOT / "configs/itercomp_stall_stop_with_titles.yaml"
CASES = CALIBRATION / "bridge_followup_cases_stop_with_titles.json"
LABELS = CALIBRATION / "sentence_labels_v3.jsonl"
ARCHIVE_MEMBER = f"{BASELINE}/compression/compression_results.jsonl"
PROMPT = """You are selecting the next search query for a multi-hop question that still needs evidence.
From Information, identify a bridge entity that is already established and helps resolve the original question. Copy its name verbatim.
Write one short search question that explicitly names that entity and asks for exactly one missing relation or property needed for the original question.
Do not ask for the already known bridge, restate the whole multi-hop question, or join two requests. If you cannot ground a bridge in Information, return null.
Return only JSON: {"bridge_entity":"name copied from Information","relation":"one missing relation","follow_up_question":"one question?"}

Question: $question
Information:
$context
"""


def words(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def mentions(text, entity):
    name = words(entity)
    return bool(name) and f" {name} " in f" {words(text)} "


def verified_sets(hop, include_titles):
    if hop["status"] == "unresolved":
        return []
    return [set(e["sentence_ids"]) for e in hop["evidence_sets"] if include_titles or not e["requires_title"]]


def completion_rank(missing_sets, ranks):
    return min(max(ranks[sid] for sid in group) for group in missing_sets)


def rank_band(gap):
    if gap <= 0:
        return "inside"
    if gap <= 10:
        return "near"
    return "far" if gap >= 15 else "middle"


def freeze_case(row, annotation, include_titles):
    hops = {hop["hop"]: hop for hop in annotation["hops"]}
    trace = row.get("iteration_trace", [])
    for current, following in zip(trace, trace[1:]):
        if current["answerable"] or (current["iteration"] > 1 and current["no_new_evidence"]):
            break  # Frozen stop would make no further controller decision here.
        if following["query"] != current["follow_up_question"] or not following["ranking_complete"]:
            raise ValueError(f"Missing archived follow-up ranking for {row['id']}")
        kept = set(current["accumulated_evidence_ids"])
        ranks = {item["id"]: i for i, item in enumerate(following["ranked_evidence"], 1)}
        for index, target in sorted(hops.items()):
            bridge_refs = set(map(int, re.findall(r"#(\d+)", target["subquestion"])))
            evidence = verified_sets(target, include_titles)
            if len(bridge_refs) != 1 or not evidence or any(group <= kept for group in evidence):
                continue
            bridge_index = next(iter(bridge_refs))
            bridge = hops.get(bridge_index)
            if (not bridge or bridge_index >= index
                    or not any(group <= kept for group in verified_sets(bridge, include_titles))
                    or not mentions(current["controller_context"], bridge["answer"])):
                continue
            missing_sets = [group - kept for group in evidence]
            target_ids = set().union(*missing_sets)
            old_rank = completion_rank(missing_sets, ranks)
            cutoff_rank = len(following["retrieved_evidence_ids"])
            return {
                "id": row["id"], "decision_iteration": current["iteration"],
                "bridge_hop": bridge_index, "target_hop": index,
                "kept_ids": current["accumulated_evidence_ids"],
                "context_sha256": hashlib.sha256(current["controller_context"].encode()).hexdigest(),
                "catalog_sha256": canonical_hash(row["segment_catalog"]),
                "spans": [[s["id"], s["paragraph_idx"], s["sentence_idx"], s["start_char"], s["end_char"]]
                          for s in row["segment_catalog"]],
                "old_query": following["query"], "archived_cutoff_rank": cutoff_rank,
                "archived_sentence_ranks": {sid: ranks[sid] for sid in sorted(target_ids)},
                "archived_completion_rank": old_rank, "band": rank_band(old_rank - cutoff_rank),
            }
    return None


def freeze_cases(archive_path, out):
    inputs, labels = CALIBRATION / "inputs.jsonl", LABELS
    annotations = {r["id"]: r for r in read_jsonl(labels)}
    with ZipFile(archive_path) as archive:
        provenance = json.loads(archive.read("provenance.json"))
        raw = archive.read(ARCHIVE_MEMBER)
    inputs_hash, labels_hash = file_hash(inputs), file_hash(labels)
    if (provenance["split"], provenance["inputs_sha256"], provenance["labels_sha256"]) != (
            "calibration", inputs_hash, labels_hash):
        raise ValueError("The baseline export must use the current calibration inputs and v3 labels")
    exported_config = provenance["configs"][BASELINE]
    config = load_config(BASELINE_CONFIG, {role: {"device": exported_config[role]["device"]}
                                          for role in ("embedding", "controller", "reader")})
    expected_config = asdict(config)
    # The calibration notebook gave both arms the historical profile name.
    expected_config["profile"] = exported_config["profile"]
    if expected_config != asdict(config_from_dict(exported_config)):
        raise ValueError("The archive configuration differs from the selected project baseline")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = {r["id"] for r in rows}
    if len(rows) != 150 or len(ids) != 150 or ids != annotations.keys():
        raise ValueError("Expected the archived rankings and labels for the same 150 questions")
    cases = [case for row in rows if (case := freeze_case(row, annotations[row["id"]], include_titles=True))]
    bands = dict(Counter(case["band"] for case in cases))
    if not {"near", "far"} <= bands.keys():
        raise ValueError("Both near- and far-cutoff cases are required")
    atomic_json(out, {"baseline": BASELINE, "include_titles": True, "source_archive": archive_path.name,
                      "source_member": ARCHIVE_MEMBER, "source_sha256": hashlib.sha256(raw).hexdigest(),
                      "inputs_sha256": inputs_hash, "labels_sha256": labels_hash,
                      "calibration_questions": len(rows), "band_counts": bands, "cases": cases})


def frozen_context(sample, case, context_config):
    paragraphs = {p.idx: p for p in sample.paragraphs}
    segments = [EvidenceSegment(sid, p, j, paragraphs[p].paragraph_text[start:end], paragraphs[p].title, start, end)
                for sid, p, j, start, end in case["spans"]]
    if canonical_hash([asdict(segment) for segment in segments]) != case["catalog_sha256"]:
        raise ValueError(f"Archived sentence catalogue changed for {sample.id}")
    accumulator = EvidenceAccumulator(segments)
    accumulator.update(case["kept_ids"])
    context = render_segments(accumulator.segments(), context_config)
    if hashlib.sha256(context.encode()).hexdigest() != case["context_sha256"]:
        raise ValueError(f"Archived controller context changed for {sample.id}")
    return segments, context


def parse_query(text, context):
    parsed = _load_controller_json(text)
    fields = {"bridge_entity", "relation", "follow_up_question"}
    if parsed is None:
        raise ValueError("Controller declined to supply a grounded query")
    if not isinstance(parsed, dict) or parsed.keys() != fields or not all(
            isinstance(value, str) and value.strip() for value in parsed.values()):
        raise ValueError("Expected a bridge, one relation and a follow-up question")
    bridge, relation, query = (parsed[key].strip() for key in ("bridge_entity", "relation", "follow_up_question"))
    if not mentions(context, bridge) or not mentions(query, bridge):
        raise ValueError("Bridge entity must appear in the retained context and the follow-up")
    if query.count("?") != 1 or not query.endswith("?") or "\n" in query:
        raise ValueError("Expected one single-line follow-up question")
    return bridge, relation, query


def retrieve(encoder, query, segments, candidates, case, missing_sets, config):
    encoded = encoder.encode([query], ["query"])[0]
    ranking = score_evidence(encoded, candidates, segments, config.itercomp.semantic_weight)
    threshold, retrieved = percentile_filter(ranking, config.itercomp.percentile, config.itercomp.percentile_method)
    ranks = {item.id: index for index, item in enumerate(ranking, 1)}
    relevant = set().union(*missing_sets)
    accumulator = EvidenceAccumulator(segments)
    accumulator.update(case["kept_ids"])
    retained = accumulator.update(retrieved)
    return {"target_ranks": {sid: ranks[sid] for sid in sorted(relevant)},
            "completion_rank": completion_rank(missing_sets, ranks), "cutoff_rank": len(retrieved),
            "threshold": threshold, "target_recovered": any(group <= set(retained) for group in missing_sets),
            "retained_ids": retained, "new_ids": [sid for sid in retained if sid not in case["kept_ids"]],
            "context": render_segments(accumulator.segments(), config.context)}


def generate_queries(rows, config):
    backend = create_backend(config.controller)
    try:
        for index, row in enumerate(rows, 1):
            backend.begin_sample()
            result = backend.generate(messages(PROMPT, row["question"], row["decision_context"]))
            row["controller_response"] = result.text
            row["controller_tokens"] = {"input": result.input_tokens, "output": result.output_tokens}
            try:
                bridge, relation, query = parse_query(result.text, row["decision_context"])
            except ValueError as exc:
                row["query_error"] = str(exc)
                row["new_query"] = None
            else:
                row.update(new_bridge=bridge, new_relation=relation, new_query=query)
            print(f"Controller {index}/{len(rows)}", flush=True)
    finally:
        backend.close()


def compare_rankings(rows, inputs, labels, config):
    encoder = create_encoder(config.embedding)
    try:
        for index, row in enumerate(rows, 1):
            sample, annotation = inputs[row["id"]], labels[row["id"]]
            segments, _ = frozen_context(sample, row, config.context)
            encoder.reset_telemetry()
            texts = [f"{s.title}: {s.text}" if config.embedding.include_titles and s.title else s.text
                     for s in segments]
            candidates = encoder.encode(texts, [s.id for s in segments])
            hops = {h["hop"]: h for h in annotation["hops"]}
            target, bridge = hops[row["target_hop"]], hops[row["bridge_hop"]]
            evidence = verified_sets(target, config.context.include_titles)
            missing_sets = [group - set(row["kept_ids"]) for group in evidence]
            target_ids = set().union(*missing_sets)
            row.update(expected_bridge=bridge["answer"], target_subquestion=target["resolved_subquestion"],
                       missing_sets=[sorted(group) for group in missing_sets],
                       target_sentences={s.id: s.text for s in segments if s.id in target_ids})
            old = row["old"] = retrieve(encoder, row["old_query"], segments, candidates, row, missing_sets, config)
            row["new"] = (retrieve(encoder, row["new_query"], segments, candidates, row, missing_sets, config)
                          if row["new_query"] else None)
            row["rank_gain"] = (old["completion_rank"] - row["new"]["completion_rank"] if row["new"] else None)
            row["effective_recovered"] = (row["new"] or old)["target_recovered"]
            row["expected_bridge_in_new_query"] = (mentions(row["new_query"], bridge["answer"])
                                                   if row["new_query"] else None)
            print(f"Retrieval {index}/{len(rows)}", flush=True)
    finally:
        encoder.close()


def compare_readers(rows, gold, config):
    backend = create_backend(config.reader)
    reader = Reader(backend, load_prompts(config)["reader"])
    try:
        for index, row in enumerate(rows, 1):
            references = [gold[row["id"]]["answer"], *gold[row["id"]]["answer_aliases"]]
            contexts = [row["old"]["context"], (row["new"] or row["old"])["context"]]
            results = {}
            for arm, context in zip(("old", "new"), contexts):
                if context not in results:
                    backend.begin_sample()
                    answer, answerable, _ = reader.answer(row["question"], context)
                    em, f1 = answer_scores(answer, references)
                    results[context] = {"answer": answer, "answerable": answerable, "em": em, "f1": f1,
                                        "context_tokens": backend.count_text(context)}
                row[f"reader_{arm}"] = results[context]
            print(f"Reader {index}/{len(rows)}", flush=True)
    finally:
        backend.close()


def summarize(rows):
    pairs = [row for row in rows if row["new"] is not None]
    gains = [row["rank_gain"] for row in pairs]
    result = {"cases": len(rows), "valid_new_queries": len(pairs), "fallbacks": len(rows) - len(pairs),
              "median_completion_rank_gain": median(gains) if gains else None,
              "ranks_improved": sum(gain > 0 for gain in gains), "ranks_worse": sum(gain < 0 for gain in gains),
              "expected_bridge_in_valid_new_query": sum(row["expected_bridge_in_new_query"] for row in pairs),
              "old_recovered": sum(row["old"]["target_recovered"] for row in rows),
              "new_recovered_with_fallback": sum(row["effective_recovered"] for row in rows),
              "old_replay_matches_archived_completion_rank": sum(
                  row["old"]["completion_rank"] == row["archived_completion_rank"] for row in rows)}
    if rows and "reader_old" in rows[0]:
        for arm in ("old", "new"):
            for metric in ("em", "f1", "context_tokens"):
                result[f"reader_{arm}_{metric}"] = sum(row[f"reader_{arm}"][metric] for row in rows) / len(rows)
    return result


def save_results(rows, out, provenance):
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "paired_results.json", rows)
    atomic_json(out / "provenance.json", provenance)
    groups = {"all": rows, **{band: [r for r in rows if r["band"] == band]
                              for band in ("inside", "near", "middle", "far")}}
    atomic_json(out / "summary.json", {band: summarize(group) for band, group in groups.items()})

    query_records, sentence_records = [], []
    for row in rows:
        old, new = row["old"], row["new"] or {}
        query_records.append({**{key: row.get(key) for key in (
            "id", "decision_iteration", "band", "expected_bridge", "target_subquestion", "old_query", "new_query",
            "new_bridge", "new_relation", "query_error", "rank_gain", "expected_bridge_in_new_query")},
            "archived_completion_rank": row["archived_completion_rank"], "old_completion_rank": old["completion_rank"],
            "new_completion_rank": new.get("completion_rank"), "old_cutoff_rank": old["cutoff_rank"],
            "new_cutoff_rank": new.get("cutoff_rank"), "old_recovered": old["target_recovered"],
            "new_recovered_with_fallback": row["effective_recovered"],
            **{f"reader_{arm}_{metric}": row.get(f"reader_{arm}", {}).get(metric)
               for arm in ("old", "new") for metric in ("answer", "em", "f1", "context_tokens")}})
        for sid, rank in old["target_ranks"].items():
            new_rank = new.get("target_ranks", {}).get(sid)
            sentence_records.append({"id": row["id"], "band": row["band"], "sentence_id": sid,
                                     "sentence_text": row["target_sentences"][sid],
                                     "archived_rank": row["archived_sentence_ranks"][sid], "old_rank": rank,
                                     "new_rank": new_rank, "rank_gain": rank - new_rank if new_rank else None,
                                     "old_cutoff_rank": old["cutoff_rank"], "new_cutoff_rank": new.get("cutoff_rank")})
    for name, records in (("queries.csv", query_records), ("sentence_ranks.csv", sentence_records)):
        with (out / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def run(config_path, cases_path, out, run_reader):
    frozen = json.loads(cases_path.read_text(encoding="utf-8"))
    inputs_path = CALIBRATION / "inputs.jsonl"
    accepted_label_hashes = {frozen["labels_sha256"], frozen.get("compatible_labels_sha256")}
    if file_hash(inputs_path) != frozen["inputs_sha256"] or file_hash(LABELS) not in accepted_label_hashes:
        raise ValueError("Calibration inputs or reviewed sentence labels differ from the frozen case selection")
    config = load_config(config_path)
    include_titles = frozen.get("include_titles", False)
    if (config.decomposition.strategy != "spacy_sentencizer" or config.itercomp.stall_policy != "stop"
            or config.embedding.include_titles != include_titles or config.context.include_titles != include_titles):
        raise ValueError("Use sentence-level stop with the same title settings as the archived decisions")
    inputs = {sample.id: sample for sample in load_inputs(inputs_path)}
    labels = {row["id"]: row for row in read_jsonl(LABELS)}
    rows = frozen["cases"]
    for row in rows:
        sample = inputs[row["id"]]
        _, context = frozen_context(sample, row, config.context)
        row.update(question=sample.question, decision_context=context)
    # Labels and the old query are kept out of the controller prompt.
    generate_queries(rows, config)
    compare_rankings(rows, inputs, labels, config)
    if run_reader:
        gold = {row["id"]: row for row in read_jsonl(CALIBRATION / "gold.jsonl")}
        compare_readers(rows, gold, config)
    provenance = {"cases_sha256": file_hash(cases_path), "labels_sha256": file_hash(LABELS),
                  "runner_sha256": file_hash(__file__),
                  "source_sha256": source_hash(), "resolved_config": asdict(config), "new_controller_prompt": PROMPT,
                  "reader_prompt": load_prompts(config)["reader"], "reader_enabled": run_reader}
    save_results(rows, out, provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-from", type=Path, help="Paired calibration ZIP containing the stop_with_titles run")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--skip-reader", action="store_true")
    args = parser.parse_args()
    if args.freeze_from:
        freeze_cases(args.freeze_from, args.cases)
    else:
        if not args.config or not args.out:
            parser.error("--config and --out are required for inference")
        run(args.config, args.cases, args.out, not args.skip_reader)


if __name__ == "__main__":
    main()
