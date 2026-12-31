"""Paired answer and evidence scoring for VIMQA baselines and IterCOMP."""
from collections import Counter, defaultdict
from statistics import fmean
import unicodedata

import numpy as np

from itercomp.reader import ABSTENTION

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


def normalize(text):
    folded = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(c for c in folded if not unicodedata.category(c).startswith("P")).split())


def token_f1(predicted, reference):
    pred, gold = predicted.split(), reference.split()
    overlap = sum((Counter(pred) & Counter(gold)).values())
    return 2.0 * overlap / (len(pred) + len(gold)) if pred and gold else float(pred == gold)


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


class SentenceAlignment:
    """Recover a release sentence when selected segments cover every non-whitespace character."""

    def __init__(self, gold, catalog):
        self.paragraphs = {p["idx"]: p["paragraph_text"] for p in gold["paragraphs"]}
        self.sentences = gold["sentences"]
        self.catalog = {segment["id"]: segment for segment in catalog}

    def recover(self, ids):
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


def score(row, gold):
    """Errors and abstentions remain in the denominator. Only parsed V4 answers count."""
    error = row.get("error")
    status = row.get("reader_parse_status")
    answer = row.get("predicted_answer") or ""
    if error:
        outcome = "error"
    elif status in ("truncated", "invalid_answer_line"):
        outcome = status
    elif row.get("reader_abstained") or abstention_kind(answer) != "answered":
        outcome = "abstained"
    else:
        outcome = "answered"

    ref = normalize(gold["answer"])
    pred = normalize(answer) if outcome == "answered" else ""
    support = gold["support"]
    paragraphs = {i for i, _ in support}
    selected = set(row["predicted_support_idxs"])
    retained = SentenceAlignment(gold, row["segment_catalog"]).recover(row["selected_evidence_ids"])
    return {
        "answer_f1": token_f1(pred, ref) if pred else 0.0,
        "answer_em": int(bool(pred) and pred == ref),
        "support_count": len(paragraphs),
        "paragraph_recall": len(paragraphs & selected) / len(paragraphs),
        "all_support_paragraphs": paragraphs <= selected,
        "sentence_recall": len(support & retained) / len(support),
        "all_support_sentences": support <= retained,
        "outcome": outcome,
        "stop": row["stop_reason"],
        "raw_tokens": row["raw_context_tokens"],
        "kept_tokens": row["compressed_context_tokens"],
        "reader_output_tokens": row["reader_output_tokens"],
        "iterations": row["iterations"],
        "seconds": row["total_seconds"],
        "unknown_citations": bool(row.get("reader_unknown_citation_ids")),
    }


def summarize(rows):
    observed = [r for r in rows if r["raw_tokens"] and r["kept_tokens"] is not None]
    result = {k: fmean(r[k] for r in rows) for k in (
        "answer_f1", "answer_em", "paragraph_recall", "all_support_paragraphs",
        "sentence_recall", "all_support_sentences", "iterations", "reader_output_tokens", "seconds")}
    result.update(
        n=len(rows),
        exact_matches=sum(r["answer_em"] for r in rows),
        pooled_context_retention=sum(r["kept_tokens"] for r in observed) / sum(r["raw_tokens"] for r in observed),
        outcomes=dict(Counter(r["outcome"] for r in rows)),
        stop_reasons=dict(Counter(r["stop"] for r in rows)),
        unknown_citation_responses=sum(r["unknown_citations"] for r in rows),
    )
    return result


def compare(v1, v4, reps=10000, seed=42):
    """Rows in each list are in frozen release order. Resample pairs in bounded batches."""
    result = {}
    for key in ("answer_f1", "answer_em"):
        diff = np.array([b[key] - a[key] for a, b in zip(v1, v4, strict=True)], dtype=float)
        rng = np.random.default_rng(seed)
        estimates = []
        for start in range(0, reps, 256):
            batch = rng.integers(0, len(diff), (min(256, reps - start), len(diff)))
            estimates.extend(diff[batch].mean(axis=1).tolist())
        estimates.sort()
        result[key] = {
            "delta": fmean(diff),
            "paired_ci95": [estimates[int(q * (reps - 1))] for q in (0.025, 0.975)],
            "improved": int(sum(diff > 0)), "worsened": int(sum(diff < 0)),
            "tied": int(sum(diff == 0)),
        }
    return result


def breakdown(v1, v4):
    """Describe the same pairs by annotation count and complete sentence coverage."""
    groups = defaultdict(list)
    for a, b in zip(v1, v4, strict=True):
        groups[f"{a['support_count']}_support_paragraphs"].append((a, b))
        coverage = (a["all_support_sentences"], b["all_support_sentences"])
        label = {(True, True): "both", (False, True): "v4_only",
                 (True, False): "v1_only", (False, False): "neither"}[coverage]
        groups["all_sentences_" + label].append((a, b))
    return {name: {"n": len(rows), "v1_f1": fmean(a["answer_f1"] for a, _ in rows),
                   "v4_f1": fmean(b["answer_f1"] for _, b in rows)}
            for name, rows in sorted(groups.items())}
