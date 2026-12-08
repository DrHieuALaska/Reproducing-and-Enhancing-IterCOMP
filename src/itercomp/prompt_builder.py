from pathlib import Path
from string import Template
import hashlib
from .config import REWRITE_STALL_POLICIES, VERIFICATION_STALL_POLICIES


def load_prompts(config):
    base = Path(__file__).parent / "prompts"
    prompts = {name: Path(getattr(config.prompts, name) or base / f"{name}.txt").read_text(encoding="utf-8")
               for name in ("controller", "reader")}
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


def render_segments(segments, config):
    return config.separator.join(
        f"{s.title}: {s.text}" if config.include_titles and s.title else s.text for s in segments)


def render_paragraphs(paragraphs, config):
    return config.separator.join(
        f"{p.title}: {p.paragraph_text}" if config.include_titles and p.title else p.paragraph_text for p in paragraphs)
