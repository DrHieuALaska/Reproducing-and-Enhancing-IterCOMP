import re

from .schemas import CallLedger
from .prompt_builder import messages
from .backends.base import GenerationFailure

ABSTENTION = "INSUFFICIENT_INFORMATION"
SENTENCE_ID = r"p\d+_s\d+"
CITATION_GROUP = re.compile(rf"\[\s*({SENTENCE_ID}(?:\s*[,;]\s*{SENTENCE_ID})*)\s*\]")
LIST_PREFIX = re.compile(r"^(?:\d+[.)]|[-*])\s+")
HEADING = re.compile(r"(?:#{1,6}\s+.*|(?:here (?:are|is)\b.*)|[^\[\]]+:)", re.IGNORECASE)
INLINE_ABSTENTION = re.compile(r"(?:^|\b)the answer is:\s*ANSWER:\s*INSUFFICIENT_INFORMATION\.?$", re.IGNORECASE)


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
        if truncated and _answer_field(_cited_line(partial_line)) is not None:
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


def _answer_field(line):
    label, separator, value = line.partition(":")
    value = value.strip()
    if separator and label.strip().upper() == "ANSWER":
        if value == "MISSING" or value.startswith("MISSING:"):
            return ""
        if value == f"{ABSTENTION}.":
            return ABSTENTION
        return value
    if INLINE_ABSTENTION.search(line):
        return ABSTENTION
    if separator and label.strip().upper() == "THE ANSWER IS" and value:
        return value
    return None


def _parse_cited_output(lines):
    answers, facts, missing = [], [], []
    for line in lines:
        line = _cited_line(line)
        label, _, value = line.partition(":")
        answer = _answer_field(line)
        if answer is not None:
            answers.append(answer)
        elif not answers:
            if label.upper() == "MISSING" and value.strip():
                missing.append(value.strip())
            elif line and not HEADING.fullmatch(line):
                ids = [sid for group in CITATION_GROUP.findall(line) for sid in re.findall(SENTENCE_ID, group)]
                facts.append({"text": line, "sentence_ids": ids})
    return (answers[0] if len(answers) == 1 else ""), facts, missing
