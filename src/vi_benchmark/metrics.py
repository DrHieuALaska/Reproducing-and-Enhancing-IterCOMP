"""Vietnamese answer, evidence, trace, and paired inference metrics."""
from collections import Counter, defaultdict
from math import comb
import re
from statistics import fmean
import unicodedata

import numpy as np

from itercomp.filtering import percentile_filter
from itercomp.reader import ABSTENTION
from itercomp.schemas import EvidenceScore
from .data import BOOLEAN_LABELS, normalize
from .retrieval import pool_metrics

BOOLEAN_EQUIVALENTS = {
    "đúng": "đúng", "có": "đúng", "đúng vậy": "đúng", "vâng": "đúng",
    "yes": "đúng", "true": "đúng",
    "không": "không", "sai": "không", "không đúng": "không", "không phải": "không",
    "no": "không", "false": "không",
}
REFUSAL_PREFIXES = (
    "không đủ thông tin", "thông tin không đủ", "thông tin được cung cấp không đủ",
    "thông tin được cung cấp không", "thông tin cung cấp không",
    "thông tin không cung cấp", "thông tin không đề cập", "thông tin không nêu",
    "tài liệu không cung cấp", "tài liệu không đề cập",
    "ngữ cảnh không cung cấp", "ngữ cảnh không đề cập",
    "không có đủ thông tin", "không có thông tin", "không có dữ liệu", "không có dữ kiện",
    "thiếu thông tin",
    "tôi không có đủ thông tin", "tôi không thể trả lời", "không thể trả lời",
    "không thể xác định", "không xác định được", "không tìm thấy thông tin",
    "insufficient information", "there is insufficient information", "not enough information",
    "i cannot answer", "i do not have enough information",
)
ENGLISH_MARKERS = frozenset("a an and are as at be by can did do does for from had has have how in is it "
                            "of on or the to was were what when where which who whose will with would".split())
VIETNAMESE_MARKERS = frozenset("ai bao cho gì khi là làm nào này những sao có của đã để được với và".split())


def normalize_punct_spaced(text):
    """NFC + casefold, replacing Unicode punctuation with spaces to avoid token merging (e.g. 0,5 -> 0 5)."""
    folded = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in folded).split())


def token_f1(predicted, reference):
    pred, gold = predicted.split(), reference.split()
    overlap = sum((Counter(pred) & Counter(gold)).values())
    return 2.0 * overlap / (len(pred) + len(gold)) if pred and gold else float(pred == gold)


def answer_metrics(answer, reference, dataset):
    answer, reference = normalize(answer), normalize(reference)
    metrics = {"answer_f1": token_f1(answer, reference)}
    if dataset == "vimqa":
        mapped = BOOLEAN_EQUIVALENTS.get(answer, answer) if reference in BOOLEAN_LABELS else answer
        metrics.update(answer_em=float(answer == reference), boolean_mapped_f1=token_f1(mapped, reference),
                       boolean_mapped_em=float(mapped == reference))
    return metrics


def language(text):
    words = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", text).casefold())
    letters = "".join(words)
    if not letters:
        return "undetermined"
    diacritics = sum(letter == "đ" or len(unicodedata.normalize("NFD", letter)) > 1 for letter in letters)
    english = sum(word in ENGLISH_MARKERS for word in words)
    if english >= 2 and english / len(words) >= 0.22 and diacritics / len(letters) <= 0.15:
        return "english"
    if diacritics or any(word in VIETNAMESE_MARKERS for word in words):
        return "vietnamese"
    return "undetermined"


def abstention_kind(raw):
    if raw is None:
        return None
    if raw.strip() == ABSTENTION:
        return "exact_sentinel"
    normalized = normalize(raw)
    if not raw.strip():
        return "empty_output"
    if normalized == normalize(ABSTENTION):
        return "sentinel_variant"
    if any(normalized == phrase or normalized.startswith(phrase + " ") for phrase in REFUSAL_PREFIXES):
        return "refusal_phrase"
    return "answered"


def measure_support(selected, gold):
    return len(selected & gold) / len(gold), gold <= selected


class SentenceAlignment:
    """Recover a release sentence when selected segments cover every non-whitespace character."""

    def __init__(self, gold, sidecar, catalog):
        self.paragraphs = {p["idx"]: p["paragraph_text"] for p in gold["paragraphs"]}
        self.sentences = sidecar["sentences"]
        self.catalog = {segment["id"]: segment for segment in catalog}

    def recover(self, ids=None, paragraphs=None):
        if ids is None:
            return {(s["paragraph_idx"], s["original_sentence_idx"]) for s in self.sentences
                    if s["paragraph_idx"] in paragraphs
                    and self.paragraphs[s["paragraph_idx"]][s["start_char"]:s["end_char"]].strip()}
        by_paragraph = defaultdict(list)
        for sid in ids:
            segment = self.catalog[sid]
            by_paragraph[segment["paragraph_idx"]].append((segment["start_char"], segment["end_char"]))
        for intervals in by_paragraph.values():
            intervals.sort()
        return {(s["paragraph_idx"], s["original_sentence_idx"]) for s in self.sentences
                if s["paragraph_idx"] in by_paragraph and self.covered(s, by_paragraph[s["paragraph_idx"]])}

    def covered(self, sentence, intervals):
        offset, end = sentence["start_char"], sentence["end_char"]
        text = self.paragraphs[sentence["paragraph_idx"]]
        if not text[offset:end].strip():
            return False
        for start, stop in intervals:
            if stop <= offset or start >= end:
                continue
            if start > offset and text[offset:start].strip():
                return False
            offset = max(offset, stop)
            if offset >= end:
                return True
        return not text[offset:end].strip()


def replay_evidence(trace, semantic_weight, percentile):
    """Replay observed queries with a new weight and the same inclusive percentile."""
    if not trace or any(not step.get("ranked_evidence") for step in trace):
        return None
    selected = set()
    for step in trace:
        scores = [EvidenceScore(row["id"], row["semantic"], row["lexical"],
                                semantic_weight * row["semantic"] + (1 - semantic_weight) * row["lexical"])
                  for row in step["ranked_evidence"]]
        _, retained = percentile_filter(scores, percentile)
        selected.update(retained)
    return selected


def evidence_metrics(dataset, arm, prediction, gold, sidecar, trace, algo):
    selected = set(prediction["predicted_support_idxs"])
    iterative = arm == "baseline"
    if dataset == "vimqa":
        gold_paragraphs = {p["idx"] for p in gold["paragraphs"] if p["is_supporting"]}
        if arm == "oracle" and selected != gold_paragraphs:
            raise ValueError(f"Oracle retained a different set of paragraphs: {gold['id']}")
        paragraph_recall, all_paragraphs = measure_support(selected, gold_paragraphs)
        gold_sentences = {tuple(pair) for pair in gold["supporting_sentences"]}
        alignment = SentenceAlignment(gold, sidecar, prediction["segment_catalog"])
        kept = alignment.recover(prediction["selected_evidence_ids"] if iterative else None, selected)
        sentence_recall, complete = measure_support(kept, gold_sentences)
        evidence = {"paragraph_recall": paragraph_recall, "all_support_paragraphs": all_paragraphs,
                    "sentence_recall": sentence_recall, "all_support_sentences": complete,
                    "sentence_precision": len(kept & gold_sentences) / len(kept) if kept else 0.0}

        def recover(ids):
            return alignment.recover(ids) & gold_sentences

        target = gold_sentences
    else:
        mapping = {passage["idx"]: passage["passage_id"] for passage in sidecar["passages"]}
        gold_ids = gold["gold_passage_ids"]
        target = set(gold_ids)
        in_pool = target.intersection(mapping.values())
        coverage = pool_metrics(gold_ids, mapping.values())
        passage_ids = set(gold_ids) if arm == "oracle" else {mapping[idx] for idx in selected}
        if arm == "oracle" and selected != set(range(len(gold_ids))):
            raise ValueError(f"Full Gold Oracle must retain every inline passage: {gold['id']}")
        if arm == "raw" and passage_ids != set(mapping.values()):
            raise ValueError(f"Raw arm must retain the full retrieved pool: {gold['id']}")
        if arm == "retrieved_gold" and passage_ids != in_pool:
            raise ValueError(f"Retrieved Gold must retain exactly the retrieved gold passages: {gold['id']}")
        recall, complete = measure_support(passage_ids, target)
        bucket = "all" if coverage["all_support_in_pool"] else "none" if coverage["no_gold_in_pool"] else "partial"
        conditional = len(passage_ids & in_pool) / len(in_pool) if in_pool and arm != "oracle" else None
        evidence = {**coverage, "pool_coverage": bucket, "overall_passage_recall": recall,
                    "all_support_passages": complete, "conditional_support_retention": conditional}
        catalog = {segment["id"]: mapping[segment["paragraph_idx"]] for segment in prediction["segment_catalog"]}
        if iterative and prediction["segment_catalog"]:
            total_by_p = defaultdict(int)
            kept_by_p = defaultdict(int)
            selected_seg_ids = set(prediction["selected_evidence_ids"])
            selected_body_chars = 0
            for seg in prediction["segment_catalog"]:
                seg_len = len(seg["text"])
                total_by_p[seg["paragraph_idx"]] += seg_len
                if seg["id"] in selected_seg_ids:
                    kept_by_p[seg["paragraph_idx"]] += seg_len
                    selected_body_chars += seg_len
            gold_char_fracs = [
                min(1.0, kept_by_p[pidx] / total_by_p[pidx])
                for pidx in kept_by_p
                if mapping.get(pidx) in target and total_by_p[pidx] > 0
            ]
            evidence["gold_passage_char_coverage"] = fmean(gold_char_fracs) if gold_char_fracs else None
            ctx_len = len(prediction.get("compressed_context") or "")
            evidence["header_char_share"] = max(0.0, (ctx_len - selected_body_chars) / ctx_len) if ctx_len else None

        def recover(ids):
            return {catalog[sid] for sid in ids} & target

    evidence["complete_evidence"] = complete
    if iterative and trace:
        first = recover(trace[0]["accumulated_evidence_ids"])
        final = recover(prediction["selected_evidence_ids"])
        evidence.update(pass_one_support_recall=len(first) / len(target),
                        pass_one_complete_evidence=first == target,
                        followup_gold_added=len(final - first))
        # Use the same logged follow-up queries and stop trajectory to compare scores offline.
        replay_trace = trace + ([prediction["stall"]] if "stall" in prediction else [])
        for name, weight in (("dense_only", 1.0), ("hybrid", algo["semantic_weight"])):
            kept = replay_evidence(replay_trace, weight, algo["percentile"])
            evidence[f"replay_{name}_support_recall"] = len(recover(kept)) / len(target) if kept is not None else None
    return evidence


def score_row(dataset, arm, prediction, raw_prediction, gold, sidecar, reader_cap, algo, token_fields):
    trace = prediction.get("iteration_trace", prediction.get("debug", {}).get("partial_iteration_trace", []))
    evidence = evidence_metrics(dataset, arm, prediction, gold, sidecar, trace, algo)
    failure = bool(prediction.get("error"))
    raw = prediction.get("reader_raw_response")
    abstention = abstention_kind(raw)
    refused = abstention in ("exact_sentinel", "sentinel_variant", "refusal_phrase", "empty_output")
    answer = "" if failure else prediction["predicted_answer"]
    scores = answer_metrics(answer, gold["answer"], dataset)
    refusal_zeroed_f1 = 0.0 if (failure or refused) else scores["answer_f1"]
    punct_spaced_f1 = 0.0 if (failure or refused) else token_f1(
        normalize_punct_spaced(answer), normalize_punct_spaced(gold["answer"]))
    generation_tokens = [prediction.get(f"{stage}_{kind}_tokens")
                         for stage in ("controller", "reader") for kind in ("input", "output")]
    raw_tokens = raw_prediction.get(token_fields[0])
    retained_tokens = prediction.get(token_fields[1])
    followups = [{"text": step["follow_up_question"], "language": language(step["follow_up_question"])}
                 for step in trace if step.get("follow_up_question")]
    calls = prediction.get("controller_calls", [])
    parse_error_count = sum(bool(call.get("parse_error")) for call in calls)
    truncations = len(prediction.get("embedding", {}).get("truncations", []))
    drift = any(item["language"] == "english" for item in followups)
    failure_mode = None
    if failure or truncations or refused or scores.get("boolean_mapped_f1", scores["answer_f1"]) < 1:
        if failure or truncations or parse_error_count:
            failure_mode = "infrastructure_or_controller"
        elif dataset == "vixstory" and arm != "oracle" and evidence["pool_coverage"] != "all":
            failure_mode = "stage_1_retrieval_miss"
        elif not evidence["complete_evidence"]:
            failure_mode = "compression_loss_with_english_drift" if drift else "compression_loss"
        elif refused:
            failure_mode = "abstention_with_evidence"
        else:
            failure_mode = "reader_error_candidate"

    return {"id": gold["id"], **scores, "refusal_zeroed_f1": refusal_zeroed_f1,
            "punct_spaced_f1": punct_spaced_f1, **evidence,
            "error": failure, "failure_mode": failure_mode, "stop_reason": prediction["stop_reason"],
            "iterations": prediction["iterations"], "controller_calls": len(calls),
            "parse_error_calls": parse_error_count, "parse_error": bool(parse_error_count),
            "format_warning_calls": sum(bool(call.get("format_warnings")) for call in calls),
            "encoder_truncations": truncations, "followups": followups, "english_followup": drift,
            "immediate_pass_two_stall": prediction.get("stall", {}).get("detected_at_iteration") == 2,
            "pass_two_attempted": len(trace) >= 2 or bool(prediction.get("stall"))
            or (prediction.get("debug", {}).get("failed_iteration_state") or {}).get("iteration") == 2,
            "pass_one_answerable_incomplete": prediction["stop_reason"] == "answerable" and len(trace) == 1
            and not evidence["complete_evidence"],
            "abstention": abstention, "abstained": refused if raw is not None else None,
            "reader_language": language(answer) if answer and not refused else None,
            "output_cap_hit": prediction.get("reader_output_tokens") == reader_cap if raw is not None else None,
            "raw_context_tokens": raw_tokens, "context_tokens": retained_tokens,
            "context_retention": retained_tokens / raw_tokens if raw_tokens and retained_tokens is not None else None,
            "total_llm_tokens": sum(generation_tokens) if None not in generation_tokens else None,
            "controller_input_tokens": generation_tokens[0], "controller_output_tokens": generation_tokens[1],
            "reader_input_tokens": generation_tokens[2], "reader_output_tokens": generation_tokens[3],
            "retrieval_seconds": sidecar.get("retrieval_seconds") if arm != "oracle" else None,
            "compression_seconds": prediction.get("compression_seconds"), "reader_seconds": prediction.get("reader_seconds"),
            "compression_and_reader_seconds": prediction.get("total_seconds"),
            **{key: gold[key] for key in ("canonical_boolean", "labeled_paragraphs", "length_band",
                                          "hop_level", "linked_passages", "scope") if key in gold}}


def mean(values):
    observed = [value for value in values if value is not None]
    return fmean(observed) if observed else None


def summarize(rows, controller_cap=None):
    summary = {"n": len(rows)}
    fields = (
        "answer_f1", "answer_em", "boolean_mapped_f1", "boolean_mapped_em",
        "refusal_zeroed_f1", "punct_spaced_f1", "paragraph_recall",
        "all_support_paragraphs", "sentence_recall", "sentence_precision", "all_support_sentences",
        "recall_at_k", "all_support_in_pool", "no_gold_in_pool", "overall_passage_recall", "all_support_passages",
        "conditional_support_retention", "gold_passage_char_coverage", "header_char_share",
        "pass_one_support_recall", "pass_one_complete_evidence",
        "followup_gold_added", "replay_dense_only_support_recall", "replay_hybrid_support_recall",
        "iterations", "controller_calls", "parse_error", "output_cap_hit", "abstained", "error",
        "pass_one_answerable_incomplete", "raw_context_tokens", "context_tokens", "context_retention",
        "total_llm_tokens", "controller_input_tokens", "controller_output_tokens",
        "reader_input_tokens", "reader_output_tokens", "retrieval_seconds", "compression_seconds", "reader_seconds",
        "compression_and_reader_seconds",
    )
    for name in fields:
        if any(name in row for row in rows):
            values = [row.get(name) for row in rows]
            summary[name] = mean(values)
            summary[f"{name}_n"] = sum(value is not None for value in values)
    paired = [row for row in rows if row["context_retention"] is not None]
    denom = sum(row["raw_context_tokens"] for row in paired)
    numer = sum(row["context_tokens"] for row in paired)
    summary["pooled_context_retention"] = numer / denom if denom else None
    summary["pooled_context_tokens"] = {"retained": numer, "raw": denom}
    summary["pooled_context_retention_n"] = len(paired)
    summary["stop_reasons"] = dict(Counter(row["stop_reason"] for row in rows))
    summary["abstention_counts"] = dict(Counter(row["abstention"] or "no_output" for row in rows))
    produced = sum(row["abstention"] is not None for row in rows)
    for kind in ("exact_sentinel", "sentinel_variant", "refusal_phrase", "empty_output"):
        summary[f"{kind}_rate"] = summary["abstention_counts"].get(kind, 0) / produced if produced else None
    summary["reader_language_counts"] = dict(Counter(row["reader_language"] for row in rows if row["reader_language"]))
    summary["failure_modes"] = dict(Counter(row["failure_mode"] for row in rows if row["failure_mode"]))
    if controller_cap is not None:
        call_count = sum(row["controller_calls"] for row in rows)
        cap_savings = 1 - call_count / (controller_cap * len(rows))
        followups = Counter(item["language"] for row in rows for item in row["followups"])
        attempted_pass_two = [row for row in rows if row["pass_two_attempted"]]
        stalls = [row for row in rows if row["stop_reason"] == "no_progress"]
        summary.update(controller_calls_saved_vs_cap=cap_savings,
                       controller_parse_error_rate_per_call=sum(row["parse_error_calls"] for row in rows) / call_count
                       if call_count else None,
                       format_warning_rate_per_call=sum(row["format_warning_calls"] for row in rows) / call_count
                       if call_count else None,
                       encoder_truncations=sum(row["encoder_truncations"] for row in rows),
                       followup_languages=dict(followups),
                       english_followup_rate=followups["english"] / sum(followups.values()) if followups else None,
                       pass_two_immediate_stall_rate=mean(row["immediate_pass_two_stall"] for row in attempted_pass_two),
                       pass_two_attempts=len(attempted_pass_two), no_progress_rate=len(stalls) / len(rows),
                       stall_by_evidence={"complete": sum(row["complete_evidence"] for row in stalls),
                                          "incomplete": sum(not row["complete_evidence"] for row in stalls),
                                          "total_complete": sum(row["complete_evidence"] for row in rows),
                                          "total_incomplete": sum(not row["complete_evidence"] for row in rows)})
    return summary


def bootstrap_interval(deltas, reps, seed, memberships=None):
    """Percentile CI. Overlapping document weights are averaged per question."""
    rng = np.random.default_rng(seed)
    values = np.asarray(deltas, dtype=float)
    if memberships is not None:
        groups = sorted({group for row in memberships for group in row})
        offsets = {group: idx for idx, group in enumerate(groups)}
        counts = np.zeros(len(groups))
        totals = np.zeros(len(groups))
        for delta, row in zip(values, memberships, strict=True):
            for group in row:
                counts[offsets[group]] += 1 / len(row)
                totals[offsets[group]] += delta / len(row)
        size = len(groups)
    else:
        size = len(values)
    estimates = []
    for start in range(0, reps, 256):
        indices = rng.integers(0, size, (min(reps - start, 256), size))
        batch = values[indices].mean(axis=1) if memberships is None else (
            totals[indices].sum(axis=1) / counts[indices].sum(axis=1))
        estimates.extend(batch.tolist())
    estimates.sort()
    return [estimates[int(q * (reps - 1))] for q in (0.025, 0.975)]


def exact_mcnemar(left, right):
    improved = sum(x < y for x, y in zip(left, right, strict=True))
    worsened = sum(x > y for x, y in zip(left, right, strict=True))
    n = improved + worsened
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(improved, worsened) + 1)) / (2 ** n))
    return {"improved": improved, "worsened": worsened, "p_value": p}


def paired_compare(left, right, dataset, memberships, reps, seed):
    if [row["id"] for row in left] != [row["id"] for row in right]:
        raise ValueError("Paired comparison requires identical ordered IDs")
    fields = ("answer_f1", "answer_em", "boolean_mapped_f1", "boolean_mapped_em") if dataset == "vimqa" else ("answer_f1",)
    result = {}
    for metric in fields:
        a = [row[metric] for row in left]
        b = [row[metric] for row in right]
        deltas = [y - x for x, y in zip(a, b, strict=True)]
        result[metric] = {"n": len(deltas), "delta": fmean(deltas),
                          "paired_ci95": bootstrap_interval(deltas, reps, seed),
                          "cluster_ci95": bootstrap_interval(deltas, reps, seed, memberships)}
        if metric.endswith("_em"):
            result[metric]["mcnemar_exact"] = exact_mcnemar(a, b)
    return result
