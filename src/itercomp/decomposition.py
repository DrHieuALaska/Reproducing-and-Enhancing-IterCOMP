"""Independent paragraph segmentation; no context expansion or text rewriting."""
import re
from .schemas import EvidenceSegment

_VI_ABBREVS = (
    "tp", "ts", "pgs", "gs", "ths", "ks", "cn", "đh", "cđ", "thpt", "thcs",
    "mr", "mrs", "ms", "dr", "prof", "st", "vs", "etc", "fig", "no",
    "q", "p", "h", "t", "x", "f", "c", "a", "b", "d", "e", "g", "i", "j", "k",
    "l", "m", "n", "o", "r", "s", "u", "v", "w", "y", "z",
)
_LEGAL_PREFIX_RE = re.compile(
    r"(?:^|\s)(?:điều|khoản|mục|chương|phần|phụ lục|bảng|hình)\s+[0-9ivxlcdm]+\.$",
    re.IGNORECASE,
)
_LIST_NUM_RE = re.compile(r"(?:^|\s)(?:[0-9]{1,3}|[a-zđ]|[ivxlcdm]{1,4})\.$", re.IGNORECASE)
_ABBREV_RE = re.compile(r"(?:^|[\s(\[\"“'])(" + "|".join(_VI_ABBREVS) + r")\.$", re.IGNORECASE)
_URL_DOMAIN_RE = re.compile(r"(?:https?://|www\.|[a-z0-9\-]+\.(?:vn|com|org|net|edu|gov|io))\S*$", re.IGNORECASE)
_ELLIPSIS_VN_RE = re.compile(r"(?:v\.v\.|vv\.|\.\.\.)$", re.IGNORECASE)
_STRONG_INTERNAL_RE = re.compile(
    r"(?<=\s)(?=(?:Điều\s+\d+\.|Khoản\s+\d+\.|[0-9]{1,2}\.\s+[A-ZĐÀ-Ỹ]|[a-z]\)\s+|Tags:|Sao chép\s+))"
)


def vi_sentence_spans(text, min_merge_chars=16, max_blob_chars=480):
    """Split Vietnamese text into ordered, non-overlapping exact (start, end) spans.

    Preserves abbreviations, Vietnamese legal/list numbering (e.g. 'Điều 12.', '1.'),
    URLs, and decimal numbers; breaks overly long unpunctuated FAQ/regulation blobs;
    and merges tiny standalone fragments so every non-whitespace character is covered.
    """
    length = len(text)
    if not text.strip():
        return []

    raw_spans = []
    start = 0

    def push(a, b):
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            raw_spans.append((a, b))

    i = 0
    while i < length:
        ch = text[i]
        if ch == "\n":
            push(start, i)
            i += 1
            while i < length and text[i].isspace():
                i += 1
            start = i
            continue

        if ch in ".!?…":
            end = i + 1
            while end < length and text[end] in ".!?…":
                end += 1
            while end < length and text[end] in "\"'”’)]}»":
                end += 1
            if end < length and not text[end].isspace():
                i += 1
                continue

            skip = False
            if ch == "." and end == i + 1:
                core = text[start:i + 1]
                if (_LEGAL_PREFIX_RE.search(core)
                        or _LIST_NUM_RE.search(core)
                        or _ABBREV_RE.search(core)
                        or _URL_DOMAIN_RE.search(core)
                        or _ELLIPSIS_VN_RE.search(core)):
                    skip = True
                else:
                    nxt = end
                    while nxt < length and text[nxt].isspace():
                        nxt += 1
                    if nxt < length and text[nxt].islower():
                        skip = True
            if skip:
                i = end
                continue

            push(start, end)
            i = end
            while i < length and text[i].isspace():
                i += 1
            start = i
            continue
        i += 1

    push(start, length)

    broken = []
    for a, b in raw_spans:
        if b - a <= max_blob_chars:
            broken.append((a, b))
            continue
        sub = text[a:b]
        cuts = [m.start() for m in _STRONG_INTERNAL_RE.finditer(sub) if m.start() > 0]
        if not cuts:
            cuts = [m.end() for m in re.finditer(r";\s+", sub)]
        if not cuts:
            broken.append((a, b))
            continue
        cur = 0
        for cut in cuts:
            if cut - cur >= min_merge_chars:
                s0, s1 = a + cur, a + cut
                while s0 < s1 and text[s0].isspace():
                    s0 += 1
                while s1 > s0 and text[s1 - 1].isspace():
                    s1 -= 1
                if s0 < s1:
                    broken.append((s0, s1))
                cur = cut
        s0, s1 = a + cur, b
        while s0 < s1 and text[s0].isspace():
            s0 += 1
        while s1 > s0 and text[s1 - 1].isspace():
            s1 -= 1
        if s0 < s1:
            broken.append((s0, s1))

    merged = []
    idx = 0
    while idx < len(broken):
        a, b = broken[idx]
        if (b - a) <= min_merge_chars and idx + 1 < len(broken):
            _, next_b = broken[idx + 1]
            broken[idx + 1] = (a, next_b)
            idx += 1
            continue
        if (b - a) <= min_merge_chars and merged:
            prev_a, _ = merged[-1]
            merged[-1] = (prev_a, b)
            idx += 1
            continue
        merged.append((a, b))
        idx += 1

    return merged


class SentenceDecomposer:
    def __init__(self, config):
        self.config = config
        self.nlp = None

    def prepare(self):
        if self.config.strategy == "vi_sentencizer":
            return
        if self.nlp is None:
            import spacy
            # Tokenizer exceptions include abbreviations. No pretrained spaCy model.
            self.nlp = spacy.blank(self.config.language)
            self.nlp.add_pipe("sentencizer")

    def decompose(self, paragraphs):
        self.prepare()
        result = []
        if self.config.strategy == "vi_sentencizer":
            for p in paragraphs:
                if not p.paragraph_text.strip():
                    continue
                for index, (start_char, end_char) in enumerate(vi_sentence_spans(p.paragraph_text)):
                    result.append(EvidenceSegment(f"p{p.idx}_s{index}", p.idx, index,
                                                  p.paragraph_text[start_char:end_char],
                                                  p.title, start_char, end_char))
            return result
        for p in paragraphs:
            if not p.paragraph_text.strip():
                continue
            doc = self.nlp(p.paragraph_text)
            index = 0
            for span in doc.sents:
                if not span.text.strip():
                    continue
                # span.text is an exact source substring, including internal whitespace.
                result.append(EvidenceSegment(f"p{p.idx}_s{index}", p.idx, index,
                                              span.text, p.title, span.start_char, span.end_char))
                index += 1
        return result
