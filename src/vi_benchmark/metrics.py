"""Vietnamese answer, evidence, trace, and paired inference metrics."""
from collections import Counter, defaultdict
from math import comb
import re
from statistics import fmean
import unicodedata

import numpy as np

from itercomp.reader import ABSTENTION
from .data import BOOLEAN_LABELS, normalize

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


def answer_metrics(answer, reference):
    answer, reference = normalize(answer), normalize(reference)
    metrics = {"answer_f1": token_f1(answer, reference)}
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


def mean(values):
    observed = [value for value in values if value is not None]
    return fmean(observed) if observed else None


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


def paired_compare(left, right, memberships, reps, seed):
    if [row["id"] for row in left] != [row["id"] for row in right]:
        raise ValueError("Paired comparison requires identical ordered IDs")
    fields = ("answer_f1", "answer_em", "boolean_mapped_f1", "boolean_mapped_em")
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
