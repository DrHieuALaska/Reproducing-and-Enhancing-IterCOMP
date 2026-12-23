from pathlib import Path
from string import Template
import hashlib
from .config import CITED_BRIDGE_FOLLOW_UP, READER_PROMPT_FILES, REWRITE_STALL_POLICIES, VERIFICATION_STALL_POLICIES


def load_prompts(config):
    base = Path(__file__).parent / "prompts"
    controller_file = "controller_bridge_memory.txt" if config.itercomp.bridge_memory else "controller.txt"
    if config.prompts.controller_query_format == "reasoning_sentence":
        controller_file = "controller_reasoning_sentence.txt"
    reader_file = READER_PROMPT_FILES[config.prompts.reader_format]
    prompts = {
        "controller": Path(config.prompts.controller or base / controller_file).read_text(encoding="utf-8"),
        "reader": Path(config.prompts.reader or base / reader_file).read_text(encoding="utf-8"),
    }
    if config.prompts.controller_query_format == CITED_BRIDGE_FOLLOW_UP:
        prompts["controller_bridge_followup"] = (base / "controller_bridge_followup.txt").read_text(encoding="utf-8")
    if config.itercomp.stall_policy in REWRITE_STALL_POLICIES:
        prompts["controller_rewrite"] = (base / "controller_rewrite.txt").read_text(encoding="utf-8")
    if config.itercomp.stall_policy in VERIFICATION_STALL_POLICIES:
        prompts["controller_verify"] = (base / "controller_verify.txt").read_text(encoding="utf-8")
    if config.itercomp.stall_policy == "followup_verified":
        prompts["controller_verify_followup"] = (base / "controller_verify_followup.txt").read_text(encoding="utf-8")
    return prompts


def prompt_hashes(prompts):
    return {name: hashlib.sha256(value.encode()).hexdigest() for name, value in prompts.items()}


def messages(template, question, context, **fields):
    # Single user message also works with Mistral templates lacking system roles.
    return [{"role": "user", "content": Template(template).substitute(question=question, context=context, **fields)}]


def render_segments(segments, config, *, include_ids=False):
    lines = []
    for segment in segments:
        text = f"{segment.title}: {segment.text}" if config.include_titles and segment.title else segment.text
        lines.append(f"[{segment.id}] {text}" if include_ids else text)
    return config.separator.join(lines)


def render_paragraphs(paragraphs, config):
    return config.separator.join(
        f"{p.title}: {p.paragraph_text}" if config.include_titles and p.title else p.paragraph_text for p in paragraphs)
