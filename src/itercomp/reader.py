import re

from .schemas import CallLedger
from .prompt_builder import messages
from .backends.base import GenerationFailure

ABSTENTION = "INSUFFICIENT_INFORMATION"
SENTENCE_ID = r"p\d+_s\d+"
CITATION_GROUP = re.compile(rf"\[\s*({SENTENCE_ID}(?:\s*[,;]\s*{SENTENCE_ID})*)\s*\]")
CITATION_ONLY = re.compile(rf"^(?:{CITATION_GROUP.pattern}\s*\.?\s*)+$")
LIST_PREFIX = re.compile(r"^(?:\d+[.)]|[-*])\s+")
HEADING = re.compile(r"(?:#{1,6}\s+.*|(?:here (?:are|is)\b.*)|[^\[\]]+:)", re.IGNORECASE)
INLINE_ANSWER = re.compile(r"(?:^|[\s(\[])ANSWER\s*:\s*(.+?)\s*$", re.IGNORECASE)
PROSE_SENTINEL = re.compile(
    r"\b(?:the\s+)?(?:correct\s+)?answer\s+is\s+(?:INSUFFICIENT_INFORMATION\b|MISSING\s*:)",
    re.IGNORECASE,
)


class Reader:
    def __init__(self, backend, template):
        self.backend = backend
        self.template = template
        self.ledger = CallLedger()

    def _generate(self, original_question, context):
        self.ledger = CallLedger()
        try:
            result = self.backend.generate(messages(self.template, original_question, context))
        except GenerationFailure as exc:
            self.ledger.add(exc.result, error=str(exc))
            raise
        self.ledger.add(result)
        return result

    def answer(self, original_question, context):
        raw = self._generate(original_question, context).text
        answer = raw.strip()
        # Explicit reader abstention convention; independent of controller judgment.
        answerable = bool(answer) and answer != ABSTENTION
        return (answer if answerable else ""), answerable, raw

    def cited_answer(self, original_question, context, selected_ids, *, max_new_tokens):
        result = self._generate(original_question, context)
        raw = result.text
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        truncated = result.finish_reason == "length" or (
            result.finish_reason is None and result.output_tokens is not None
            and result.output_tokens >= max_new_tokens
        )
        partial_line = ""
        if truncated and lines and not raw.endswith(("\n", "\r")) and raw.splitlines()[-1].strip():
            partial_line = lines.pop()
        answer, facts, missing = _parse_cited_output(lines)
        # Preserve an explicit, complete decision if only later commentary was cut off.
        if truncated and _answer_field(_cited_line(partial_line))[0]:
            answer = ""
        abstained = answer == ABSTENTION
        answerable = bool(answer) and not abstained
        citations = list(dict.fromkeys(sid for fact in facts for sid in fact["sentence_ids"]))
        allowed = set(selected_ids)
        return {
            "predicted_answer": answer if answerable else "",
            "predicted_answerable": answerable,
            "reader_raw_response": raw,
            "reader_parse_status": "parsed" if answer else "truncated" if truncated else "invalid_answer_line",
            "reader_abstained": abstained,
            "reader_cited_facts": facts,
            "reader_missing_links": missing,
            "reader_cited_sentence_ids": citations,
            "reader_unknown_citation_ids": [sid for sid in citations if sid not in allowed],
            "reader_finish_reason": result.finish_reason,
            "reader_output_truncated": truncated,
        }


def _cited_line(line):
    return LIST_PREFIX.sub("", line).replace("**", "").strip()


def _normalize_candidate(value):
    value = value.strip()
    if not value or CITATION_ONLY.fullmatch(value):
        return None
    upper = value.upper().rstrip(".")
    if upper == ABSTENTION or upper == "MISSING" or upper.startswith("MISSING:"):
        return ABSTENTION
    nested = re.match(r"^ANSWER\s*:\s*(.+)$", value, re.IGNORECASE)
    if nested:
        return _normalize_candidate(nested.group(1))
    return value


def _answer_field(line):
    label, separator, value = line.partition(":")
    if separator and label.strip().upper() == "ANSWER":
        cand = _normalize_candidate(value)
        return (1, cand) if cand is not None else (0, None)

    if separator and label.strip().upper() == "THE ANSWER IS":
        tier = 2 if re.match(r"^\s*ANSWER\s*:", value, re.IGNORECASE) else 3
        cand = _normalize_candidate(value)
        return (tier, cand) if cand is not None else (0, None)

    match = INLINE_ANSWER.search(line)
    if match:
        raw_val = match.group(1).strip()
        if "[" in line[:match.start() + 8] and raw_val.endswith("]"):
            raw_val = raw_val[:-1].strip()
        elif "(" in line[:match.start() + 8] and raw_val.endswith(")"):
            raw_val = raw_val[:-1].strip()
        cand = _normalize_candidate(raw_val)
        return (2, cand) if cand is not None else (0, None)

    if PROSE_SENTINEL.search(line):
        return (2, ABSTENTION)

    return (0, None)


def _dedup_key(val):
    return ABSTENTION if val == ABSTENTION else re.sub(r"\W+", " ", val.casefold()).strip()


def _parse_cited_output(lines):
    cleaned = [_cited_line(raw_line) for raw_line in lines]
    extracted = [_answer_field(line) for line in cleaned]
    present_tiers = [tier for tier, _ in extracted if tier]
    winning_tier = min(present_tiers) if present_tiers else 0

    answers, facts, missing = [], [], []
    for line, (tier, ans) in zip(cleaned, extracted):
        label, sep, value = line.partition(":")
        if sep and label.strip().upper() == "ANSWER" and value.strip().upper().startswith("MISSING:"):
            detail = value.strip()[len("MISSING:"):].strip()
            if detail:
                missing.append(detail)
        if winning_tier and tier == winning_tier:
            answers.append(ans)
        elif not answers:
            if sep and label.strip().upper() == "MISSING" and value.strip():
                missing.append(value.strip())
            elif line and not HEADING.fullmatch(line):
                ids = [sid for group in CITATION_GROUP.findall(line) for sid in re.findall(SENTENCE_ID, group)]
                facts.append({"text": line, "sentence_ids": ids})

    if not answers:
        return (ABSTENTION if missing else ""), facts, missing
    return (answers[-1] if len({_dedup_key(x) for x in answers}) == 1 else ""), facts, missing
