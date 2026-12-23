"""Original filtering/controller loop, independent of reader execution."""
from copy import deepcopy
from dataclasses import asdict
import re
import time
import traceback
from .accumulation import EvidenceAccumulator
from .backends.base import GenerationFailure
from .config import (
    CITED_BRIDGE_FOLLOW_UP, EVIDENCE_TO_ANSWER_VERIFIER, FOLLOWUP_KEEP_LIMIT, FOLLOWUP_SELECTION_MIN_HITS,
    FOLLOWUP_SELECTION_POLICIES,
    REWRITE_STALL_POLICIES, STALL_VERIFIER_TOP_K, VERIFICATION_STALL_POLICIES,
)
from .controller import Controller
from .decomposition import ParagraphDecomposer, SentenceDecomposer
from .filtering import percentile_filter, top_unselected
from .prompt_builder import render_paragraphs, render_segments
from .reader import Reader
from .relevance import score_evidence
from .schemas import EvidenceSegment
from .stopping import NO_PROGRESS, stalled, stop_reason
from .telemetry import measured, sum_known


def query_key(query):
    return " ".join(re.findall(r"\w+", query.casefold()))


def remember_bridge(bridges, entity, retained_segments, context_config):
    if entity is None:
        return {"outcome": "no_proposal"}
    if any(entry["entity"].casefold() == entity.casefold() for entry in bridges):
        return {"outcome": "already_known", "entity": entity}

    name = re.compile(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", flags=re.IGNORECASE)
    matches = []
    for segment in retained_segments:
        fact = render_segments([segment], context_config)
        if name.search(fact):
            matches.append({"entity": entity, "fact": fact, "source_sentence_id": segment.id})
    if not matches:
        return {"outcome": "no_matching_sentence", "entity": entity}
    if len(matches) > 1:
        return {"outcome": "ambiguous_source", "entity": entity,
                "candidate_sentence_ids": [match["source_sentence_id"] for match in matches]}
    bridge = matches[0]
    bridges.append(bridge)
    return {"outcome": "added", **bridge}


class CompressionPipeline:
    def __init__(self, config, prompts, encoder=None, controller_backend=None):
        self.config = config
        self.decomposer = (ParagraphDecomposer() if config.decomposition.strategy == "paragraph"
                           else SentenceDecomposer(config.decomposition))
        self.encoder = encoder
        policy = config.itercomp.stall_policy
        self.rewrite_prompt = prompts["controller_rewrite"] if policy in REWRITE_STALL_POLICIES else None
        self.verify_prompt = prompts["controller_verify"] if policy in VERIFICATION_STALL_POLICIES else None
        self.followup_verify_prompt = prompts["controller_verify_followup"] if policy == "followup_verified" else None
        self.bridge_follow_up_prompt = (prompts["controller_bridge_followup"]
                                        if config.prompts.controller_query_format == CITED_BRIDGE_FOLLOW_UP else None)
        first_query_sentence = None
        if config.prompts.controller_query_format == "reasoning_sentence":
            sentencizer = (self.decomposer if isinstance(self.decomposer, SentenceDecomposer)
                           else SentenceDecomposer(config.decomposition))
            first_query_sentence = sentencizer.first_sentence
        self.controller = Controller(
            controller_backend, prompts["controller"], config.itercomp.controller_retries,
            config.itercomp.answerable_follow_up_policy,
            first_query_sentence=first_query_sentence) if controller_backend else None

    def _retrieve(self, query, iteration, segments, representations, timings):
        c = self.config
        with measured(timings, "query_encoding_seconds", c.embedding.device):
            encoded = self.encoder.encode([query], [f"query_{iteration}"])[0]
        with measured(timings, "filter_seconds", "cpu"):
            ranked = score_evidence(encoded, representations, segments, c.itercomp.semantic_weight)
            threshold, retrieved = percentile_filter(ranked, c.itercomp.percentile, c.itercomp.percentile_method)
        return ranked, threshold, retrieved

    def _rewrite_query(self, question, context, attempt, seen_queries):
        attempt["controller_call_index"] = len(self.controller.ledger.calls)
        with measured(attempt, "rewrite_wall_seconds", self.config.controller.device):
            try:
                rewritten = self.controller.rewrite_follow_up(
                    self.rewrite_prompt, question, context, attempt["query"])
            except GenerationFailure:
                attempt["outcome"] = "generation_error"
                return None
        attempt["rewritten_query"] = rewritten
        if rewritten is None:
            attempt["outcome"] = "invalid_response"
            return None
        key = query_key(rewritten)
        if not key or key in seen_queries:
            attempt["outcome"] = "repeated_or_empty_query"
            return None
        return rewritten

    def _verify_candidates(self, query, shortlist, catalog, verification, *, followup_selection=False):
        prompt = self.followup_verify_prompt if followup_selection else self.verify_prompt
        max_choices = FOLLOWUP_KEEP_LIMIT if followup_selection else 1
        call_type = "followup_verify" if followup_selection else "stall_verify"
        verification.update(candidate_evidence_ids=shortlist,
                            controller_call_index=len(self.controller.ledger.calls),
                            outcome="error")
        selection_key = "selected_evidence_ids" if followup_selection else "selected_evidence_id"
        verification[selection_key] = [] if followup_selection else None
        with measured(verification, "wall_seconds", self.config.controller.device):
            try:
                outcome, selected = self.controller.verify_follow_up(
                    prompt, query, [catalog[sid] for sid in shortlist], max_choices=max_choices, call_type=call_type)
            except GenerationFailure:
                outcome, selected = "generation_error", []
        verification["outcome"] = outcome
        verification[selection_key] = selected if followup_selection else next(iter(selected), None)
        return selected

    def compress(self, sample, method="itercomp", oracle_support_idxs=None):
        c = self.config
        result = {"id": sample.id, "question": sample.question, "method": method,
                  "raw_context": render_paragraphs(sample.paragraphs, c.context),
                  "segment_catalog": [], "selected_evidence_ids": [], "predicted_support_idxs": [],
                  "iterations": 0, "controller_input_tokens": 0, "controller_output_tokens": 0,
                  "controller_llm_calls": 0, "stop_reason": "error", "timings": {},
                  "compressed_context": "", "error": None}
        trace = []
        pending_step = None
        timings = result["timings"]
        if self.encoder:
            self.encoder.reset_telemetry()
        if self.controller:
            self.controller.reset()
            self.controller.backend.begin_sample()
        start = time.perf_counter()
        try:
            if method in ("raw", "oracle"):
                paragraphs = sample.paragraphs
                if method == "oracle":
                    if oracle_support_idxs is None:
                        raise ValueError("Oracle requires explicitly isolated supporting paragraph selection")
                    paragraphs = [p for p in paragraphs if p.idx in oracle_support_idxs]
                result["compressed_context"] = render_paragraphs(paragraphs, c.context)
                result["predicted_support_idxs"] = sorted(p.idx for p in paragraphs)
                result["stop_reason"] = "baseline"
            elif method == "itercomp":
                if self.encoder is None or self.controller is None:
                    raise ValueError("IterCOMP requires encoder and controller")
                with measured(timings, "decomposition_seconds", "cpu"):
                    segments = self.decomposer.decompose(sample.paragraphs)
                result["segment_catalog"] = [asdict(s) for s in segments]
                if not segments:
                    raise ValueError("No nonempty evidence segments")
                texts = [f"{s.title}: {s.text}" if c.embedding.include_titles and s.title else s.text for s in segments]
                with measured(timings, "evidence_encoding_seconds", c.embedding.device):
                    representations = self.encoder.encode(texts, [s.id for s in segments])
                accumulator = EvidenceAccumulator(segments)
                current_query = sample.question
                seen_queries = set()
                known_bridges = []
                policy = c.itercomp.stall_policy
                for iteration in range(1, c.itercomp.max_iterations + 1):
                    step_times = {}
                    ranked, threshold, retrieved = self._retrieve(
                        current_query, iteration, segments, representations, step_times)
                    previous = set(accumulator.ids())
                    accepted = retrieved
                    if iteration > 1 and policy in FOLLOWUP_SELECTION_POLICIES:
                        new_hits = [sid for sid in retrieved if sid not in previous]
                        if len(new_hits) >= FOLLOWUP_SELECTION_MIN_HITS:
                            shortlist = new_hits[:STALL_VERIFIER_TOP_K]
                            selection = {"iteration": iteration, "query": current_query,
                                         "new_candidate_count": len(new_hits), "candidate_evidence_ids": shortlist}
                            result.setdefault("followup_selections", []).append(selection)
                            if self.followup_verify_prompt is not None:
                                accepted = self._verify_candidates(current_query, shortlist, accumulator.catalog,
                                                                   selection, followup_selection=True)
                                if selection["outcome"] in ("invalid_response", "generation_error"):
                                    accepted = shortlist[:FOLLOWUP_KEEP_LIMIT]
                                    selection["fallback_evidence_ids"] = accepted
                            else:
                                accepted = shortlist[:FOLLOWUP_KEEP_LIMIT]
                                selection.update(outcome="top2", selected_evidence_ids=accepted)
                    accumulated = accumulator.update(accepted)
                    explored = None
                    attempt = None
                    verified = []
                    if policy != "none" and stalled(iteration, accumulated, previous):
                        key = query_key(current_query)
                        stall = {"detected_at_iteration": iteration, "query": current_query,
                                 "repeated_query": key in seen_queries,
                                 "retrieved_evidence_ids": retrieved, "threshold": threshold, **step_times}
                        if policy == "explore" or (policy == "explore_once" and not result.get("explore_passes")):
                            explored = top_unselected(ranked, accumulated, c.itercomp.explore_top_m)
                            if explored:
                                percentile_retrieved = retrieved
                                retrieved = retrieved + explored
                                accumulated = accumulator.update(explored)
                                result["explore_passes"] = result.get("explore_passes", 0) + 1
                            else:
                                stall["candidate_pool_exhausted"] = True
                        if policy == "verified" and "stall_verification" not in result:
                            # All percentile hits are already selected at a stall.
                            shortlist = top_unselected(ranked, accumulated, STALL_VERIFIER_TOP_K)
                            if shortlist:
                                verification = result["stall_verification"] = dict(stall)
                                verified = self._verify_candidates(current_query, shortlist, accumulator.catalog,
                                                                   verification)
                                if verified:
                                    percentile_retrieved = retrieved
                                    retrieved = retrieved + verified
                                    accumulated = accumulator.update(verified)
                            else:
                                stall["candidate_pool_exhausted"] = True
                        if policy in REWRITE_STALL_POLICIES and "stall_rewrite" not in result:
                            if len(previous) == len(segments):
                                stall["candidate_pool_exhausted"] = True
                            else:
                                attempt = result["stall_rewrite"] = dict(stall, outcome="started")
                                seen_queries.add(key)
                                rewritten = self._rewrite_query(
                                    sample.question, result["compressed_context"], attempt, seen_queries)
                                if rewritten is not None:
                                    current_query = rewritten
                                    step_times = {}
                                    ranked, threshold, retrieved = self._retrieve(
                                        rewritten, iteration, segments, representations, step_times)
                                    retry_evidence = retrieved
                                    if self.verify_prompt is not None:
                                        shortlist = [sid for sid in retrieved if sid not in previous][:STALL_VERIFIER_TOP_K]
                                        if shortlist:
                                            verification = attempt["verification"] = {}
                                            retry_evidence = self._verify_candidates(
                                                rewritten, shortlist, accumulator.catalog, verification)
                                    accumulated = accumulator.update(retry_evidence)
                                    gained = [sid for sid in accumulated if sid not in previous]
                                    outcome = "verification_rejected" if "verification" in attempt else "no_new_evidence"
                                    attempt.update(rewritten_retrieved_evidence_ids=retrieved,
                                                   rewritten_threshold=threshold, new_evidence_ids=gained,
                                                   rewritten_retrieval_timings=step_times.copy(),
                                                   outcome="recovered" if gained else outcome)
                        if stalled(iteration, accumulated, previous):
                            result["stall"] = stall
                            result["stop_reason"] = NO_PROGRESS
                            break
                    retained_segments = accumulator.segments()
                    context = render_segments(retained_segments, c.context)
                    bridges_at_decision = known_bridges.copy() if c.itercomp.bridge_memory else None
                    controller_context = (render_segments(retained_segments, c.context, include_ids=True)
                                          if c.itercomp.bridge_memory else context)
                    result["selected_evidence_ids"] = accumulated
                    result["compressed_context"] = context
                    result["predicted_support_idxs"] = sorted({s.paragraph_idx for s in accumulator.segments()})
                    # Preserve the actual supplied state even when no valid judgment
                    # can be parsed. This is debugging data, never a synthetic trace.
                    pending_step = {"iteration": iteration, "query": current_query,
                                    "retrieved_evidence_ids": retrieved,
                                    "accumulated_evidence_ids": accumulated,
                                    "controller_context": controller_context, "threshold": threshold,
                                    "ranked_evidence": [asdict(s) for s in ranked] if c.itercomp.full_rankings else None}
                    if bridges_at_decision is not None:
                        pending_step["known_bridges"] = bridges_at_decision
                    before = len(self.controller.ledger.calls)
                    with measured(step_times, "controller_wall_seconds", c.controller.device):
                        judgment = self.controller.judge(sample.question, controller_context,
                                                         known_bridges=bridges_at_decision)
                    follow_up = judgment.follow_up_question
                    bridge_attempt = None
                    if self.bridge_follow_up_prompt and not judgment.answerable and iteration < c.itercomp.max_iterations:
                        with measured(step_times, "bridge_follow_up_wall_seconds", c.controller.device):
                            bridge_attempt = self.controller.bridge_follow_up(
                                self.bridge_follow_up_prompt, sample.question,
                                render_segments(retained_segments, c.context, include_ids=True), set(accumulated))
                        follow_up = bridge_attempt.get("follow_up_question", follow_up)
                    calls = self.controller.ledger.calls[before:]
                    key = query_key(current_query)
                    step = {"iteration": iteration, "query": current_query,
                            "retrieved_evidence_ids": retrieved, "accumulated_evidence_ids": accumulated,
                            "new_evidence_ids": [sid for sid in accumulated if sid not in previous],
                            "removed_evidence_ids": [], "repeated_query": key in seen_queries,
                            "no_new_evidence": not bool(set(accumulated) - previous),
                            "controller_context": controller_context, "answerable": judgment.answerable,
                            "follow_up_question": follow_up,
                            "controller_format_warnings": list(judgment.format_warnings),
                            "threshold": threshold, "percentile": c.itercomp.percentile,
                            "percentile_method": c.itercomp.percentile_method,
                            "controller_calls": deepcopy(calls),
                            "controller_input_tokens": sum_known(*(v["input_tokens"] for v in calls)),
                            "controller_output_tokens": sum_known(*(v["output_tokens"] for v in calls)),
                            "controller_seconds": sum(v["latency_seconds"] for v in calls),
                            "controller_context_tokens": self.controller.backend.count_text(controller_context),
                            **step_times}
                    if bridge_attempt is not None:
                        step["baseline_follow_up_question"] = judgment.follow_up_question
                        step["bridge_follow_up"] = bridge_attempt
                    if bridges_at_decision is not None:
                        step["known_bridges"] = bridges_at_decision
                        step["bridge_update"] = remember_bridge(known_bridges, judgment.bridge_entity,
                                                                 retained_segments, c.context)
                    if explored:
                        step.update(stall_action="explore", explored_evidence_ids=explored,
                                    percentile_retrieved_evidence_ids=percentile_retrieved)
                    if verified:
                        step.update(stall_action="verified", percentile_retrieved_evidence_ids=percentile_retrieved)
                    if attempt:
                        step["stall_action"] = policy
                    if c.itercomp.full_rankings:
                        step.update(ranking_complete=True, ranked_evidence=[asdict(s) for s in ranked])
                    trace.append(step)
                    pending_step = None
                    seen_queries.add(key)
                    result["iterations"] = len(trace)
                    reason = stop_reason(judgment.answerable, iteration, c.itercomp.max_iterations)
                    if reason:
                        result["stop_reason"] = reason
                        break
                    current_query = follow_up
                result["iteration_trace"] = trace
            else:
                raise ValueError(f"Unknown method: {method}")
        except Exception as exc:
            result["error"] = {"type": type(exc).__name__, "message": str(exc)}
            result["debug"] = {"partial_iteration_trace": trace, "failed_iteration_state": pending_step,
                               "traceback": traceback.format_exc()}
            # No invented controller judgment or validator-compatible partial trace.
            result.pop("iteration_trace", None)
            result["stop_reason"] = "error"
        finally:
            if method == "itercomp" and self.controller:
                ledger = self.controller.ledger
                result.update(controller_input_tokens=ledger.total("input_tokens"),
                              controller_output_tokens=ledger.total("output_tokens"),
                              controller_llm_calls=len(ledger.calls), controller_calls=deepcopy(ledger.calls))
                result["controller_format_warning_count"] = sum(len(call.get("format_warnings", [])) for call in ledger.calls)
            if method == "itercomp" and self.encoder:
                result["embedding"] = {"forward_calls": self.encoder.forward_calls,
                                       "encoded_texts": self.encoder.encoded_texts,
                                       "truncations": list(self.encoder.events),
                                       "candidate_cache": "per-sample only; reused across iterations"}
            result["compression_seconds"] = time.perf_counter() - start
        return result


class ReaderPipeline:
    def __init__(self, config, prompts, backend, reference_tokenizer=None):
        self.config = config
        self.reader = Reader(backend, prompts["reader"])
        self.reference_tokenizer = reference_tokenizer

    def read(self, artifact, *, draft_answer=None):
        record = deepcopy(artifact)
        record.update(predicted_answer="", predicted_answerable=False, reader_raw_response=None,
                      reader_input_tokens=0, reader_output_tokens=0)
        start = time.perf_counter()
        self.reader.ledger.calls.clear()
        self.reader.backend.begin_sample()
        try:
            # Reader-specific accounting is recomputed, without changing any context text.
            with measured(record.setdefault("reader_timings", {}), "token_counting_seconds", "cpu"):
                record["raw_context_tokens"] = self.reader.backend.count_text(artifact["raw_context"])
                record["compressed_context_tokens"] = self.reader.backend.count_text(artifact["compressed_context"])
                for step in record.get("iteration_trace", []):
                    step["context_tokens"] = self.reader.backend.count_text(step["controller_context"])
                if self.reference_tokenizer:
                    record["reference_raw_context_tokens"] = self.reference_tokenizer.count_text(artifact["raw_context"])
                    record["reference_compressed_context_tokens"] = self.reference_tokenizer.count_text(artifact["compressed_context"])
            if not artifact.get("error"):
                reader_format = self.config.prompts.reader_format
                if reader_format != "answer_only":
                    selected_ids = artifact["selected_evidence_ids"]
                    catalog = {segment["id"]: segment for segment in artifact["segment_catalog"]}
                    segments = [EvidenceSegment(**catalog[sid]) for sid in selected_ids]
                    context = render_segments(segments, self.config.context, include_ids=True)
                    record["reader_context_tokens"] = self.reader.backend.count_text(context)
                    cap = self.config.reader.max_new_tokens if reader_format != "cited_facts" else None
                    fields = {}
                    if reader_format == EVIDENCE_TO_ANSWER_VERIFIER:
                        if draft_answer is None:
                            raise ValueError("The verifier requires an archived draft")
                        record["reader_draft_answer"] = draft_answer
                        fields["draft_answer"] = draft_answer or "(No usable draft answer.)"
                    record.update(self.reader.cited_answer(artifact["question"], context, selected_ids,
                                                           max_new_tokens=cap,
                                                           revised=reader_format in ("revised_cited_facts", EVIDENCE_TO_ANSWER_VERIFIER),
                                                           **fields))
                else:
                    answer, answerable, raw = self.reader.answer(artifact["question"], artifact["compressed_context"])
                    record.update(predicted_answer=answer, predicted_answerable=answerable, reader_raw_response=raw)
        except Exception as exc:
            record["error"] = {"type": type(exc).__name__, "message": str(exc), "stage": "read"}
            record["stop_reason"] = "error"
        finally:
            ledger = self.reader.ledger
            record.update(reader_input_tokens=ledger.total("input_tokens"),
                          reader_output_tokens=ledger.total("output_tokens"),
                          reader_llm_calls=len(ledger.calls), reader_calls=deepcopy(ledger.calls))
            record["reader_seconds"] = time.perf_counter() - start
            record["reader_inference_seconds"] = sum(v["latency_seconds"] for v in ledger.calls)
            record["total_seconds"] = artifact["compression_seconds"] + record["reader_seconds"]
            record["llm_calls"] = artifact["controller_llm_calls"] + len(ledger.calls)
        return record
