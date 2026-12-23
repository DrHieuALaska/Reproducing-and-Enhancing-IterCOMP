import json
import re
from .schemas import Judgment, CallLedger
from .prompt_builder import messages
from .backends.base import GenerationFailure


def _load_controller_json(text):
    body = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", body, flags=re.DOTALL | re.IGNORECASE)
    if match:
        body = match.group(1).strip()
    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate controller JSON field")
            obj[key] = value
        return obj
    try:
        return json.loads(body, object_pairs_hook=unique_keys)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Controller did not return valid JSON") from exc


def parse_judgment(text, *, answerable_follow_up_policy="strict", with_bridge=False, first_query_sentence=None):
    """Validate a judgment, optionally logging normalization of an unused field.

    Standalone parsing remains strict by default. The pipeline passes its explicit
    configured policy. Only a valid answerable label with a string follow-up can
    be normalized; no label is inferred and no missing/malformed field is repaired.
    """
    if answerable_follow_up_policy not in ("strict", "normalize_unused"):
        raise ValueError("Unknown answerable follow-up policy")
    value = _load_controller_json(text)
    bridge_warnings = ()
    bridge = None
    if with_bridge and isinstance(value, dict):
        if "bridge_entity" not in value:
            bridge_warnings = ("missing_bridge_entity",)
        proposed = value.pop("bridge_entity", None)
        if isinstance(proposed, str) and proposed.strip() and value.get("answer") == "unanswerable":
            bridge = proposed.strip()
        elif proposed is not None:
            bridge_warnings = ("unused_or_invalid_bridge_entity",)
    query_field = "reasoning_sentence" if first_query_sentence is not None else "follow_up_question"
    if not isinstance(value, dict) or set(value) != {"answer", query_field}:
        raise ValueError(f"Controller JSON must contain exactly answer and {query_field}")
    label, follow = value["answer"], value[query_field]
    if label not in ("answerable", "unanswerable"):
        raise ValueError("Invalid controller answerability label")
    if follow is not None and not isinstance(follow, str):
        raise ValueError(f"Controller {query_field} must be a string or null")
    warnings = ()
    if label == "answerable":
        if follow is not None:
            if answerable_follow_up_policy == "strict":
                raise ValueError("An answerable decision requires a null follow-up")
            # The answerable branch terminates before any follow-up is used.
            # Retain the original response in the call ledger and flag the mismatch.
            warnings = ("unused_follow_up_ignored_for_answerable",)
            follow = None
    elif not isinstance(follow, str) or not follow.strip():
        raise ValueError("An unanswerable decision requires a nonempty follow-up")
    elif first_query_sentence is not None:
        sentence = first_query_sentence(follow)
        if sentence.rstrip("\"'”’)]").endswith("?"):
            raise ValueError("A reasoning query must be a statement")
        if sentence != follow.strip():
            warnings = ("used_first_reasoning_sentence",)
        follow = sentence
    return Judgment(label == "answerable", follow, warnings + bridge_warnings, bridge)


def _parse_rewrite(text):
    value = _load_controller_json(text)
    if not isinstance(value, dict) or set(value) != {"follow_up_question"}:
        raise ValueError("Stall rewrite JSON must contain exactly follow_up_question")
    follow = value["follow_up_question"]
    if not isinstance(follow, str) or not follow.strip():
        raise ValueError("A stall rewrite requires a nonempty follow-up question")
    return follow.strip()


def _parse_bridge_follow_up(text, retained_ids):
    value = _load_controller_json(text)
    if value is None:
        return {"outcome": "declined"}
    if not isinstance(value, dict) or set(value) != {"source_sentence_ids", "follow_up_question"}:
        raise ValueError("Expected exactly source_sentence_ids and follow_up_question")
    sources = value["source_sentence_ids"]
    if (not isinstance(sources, list) or not sources
            or any(not isinstance(sid, str) or sid not in retained_ids for sid in sources)
            or len(set(sources)) != len(sources)):
        raise ValueError("Expected distinct source_sentence_ids from the retained information")
    query = value["follow_up_question"]
    if not isinstance(query, str):
        raise ValueError("Expected a follow-up question")
    query = query.strip()
    if query.count("?") != 1 or not query.endswith("?") or len(query.splitlines()) != 1 or not query[:-1].strip():
        raise ValueError("Expected one single-line follow-up question")
    return {"outcome": "accepted", "source_sentence_ids": sources, "follow_up_question": query}


class Controller:
    def __init__(self, backend, template, retries=0, answerable_follow_up_policy="strict", *,
                 first_query_sentence=None):
        self.backend = backend
        self.template = template
        self.retries = retries
        self.answerable_follow_up_policy = answerable_follow_up_policy
        self.first_query_sentence = first_query_sentence
        self.ledger = CallLedger()

    def reset(self):
        self.ledger = CallLedger()

    def _generate(self, prompt, **metadata):
        try:
            result = self.backend.generate(prompt)
        except GenerationFailure as exc:
            self.ledger.add(exc.result, error=str(exc), **metadata)
            raise
        self.ledger.add(result, **metadata)
        return result

    def judge(self, original_question, context, *, known_bridges=None):
        bridge_fields = {} if known_bridges is None else {
            "known_bridges": json.dumps(known_bridges, ensure_ascii=False, indent=2)}
        prompt = messages(self.template, original_question, context, **bridge_fields)
        for attempt in range(self.retries + 1):
            result = self._generate(prompt, attempt=attempt + 1)
            try:
                judgment = parse_judgment(result.text, answerable_follow_up_policy=self.answerable_follow_up_policy,
                                          with_bridge=known_bridges is not None,
                                          first_query_sentence=self.first_query_sentence)
                self.ledger.calls[-1]["parsed_judgment"] = {
                    "answer": "answerable" if judgment.answerable else "unanswerable",
                    "follow_up_question": judgment.follow_up_question}
                if known_bridges is not None:
                    self.ledger.calls[-1]["parsed_judgment"]["bridge_entity"] = judgment.bridge_entity
                if judgment.format_warnings:
                    self.ledger.calls[-1]["format_warnings"] = list(judgment.format_warnings)
                return judgment
            except ValueError as exc:
                self.ledger.calls[-1]["parse_error"] = str(exc)
                if attempt == self.retries:
                    raise

    def rewrite_follow_up(self, template, original_question, context, previous_query):
        """One generation for a replacement query, with no change to answerability."""
        prompt = messages(template, original_question, context, previous_query=previous_query)
        result = self._generate(prompt, attempt=1, call_type="stall_rewrite")
        try:
            rewritten_query = _parse_rewrite(result.text)
        except ValueError as exc:
            self.ledger.calls[-1]["parse_error"] = str(exc)
            return None
        self.ledger.calls[-1]["rewritten_query"] = rewritten_query
        return rewritten_query

    def bridge_follow_up(self, template, original_question, context, retained_ids):
        prompt = messages(template, original_question, context)
        try:
            result = self._generate(prompt, attempt=1, call_type="bridge_follow_up")
        except GenerationFailure:
            return {"outcome": "generation_error"}
        try:
            return _parse_bridge_follow_up(result.text, retained_ids)
        except ValueError as exc:
            self.ledger.calls[-1]["parse_error"] = str(exc)
            return {"outcome": "invalid_response"}

    def verify_follow_up(self, template, question, candidates, *, max_choices=1, call_type="stall_verify"):
        """Choose sentences from the shortlist, or decline."""
        labels = {f"S{i}": candidate for i, candidate in enumerate(candidates, start=1)}
        context = "\n".join(f"{label}: {sentence.text}" for label, sentence in labels.items())
        result = self._generate(messages(template, question, context), call_type=call_type)
        response = result.text.strip().upper()
        if response == "NONE":
            return "none", []
        choices = [value.strip() for value in response.split(",")]
        if len(choices) > max_choices or len(choices) != len(set(choices)) or not set(choices) <= labels.keys():
            self.ledger.calls[-1]["parse_error"] = f"Expected up to {max_choices} distinct listed IDs or NONE"
            return "invalid_response", []
        return "accepted", [labels[choice].id for choice in choices]
