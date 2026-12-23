from pathlib import Path
from string import Template
import hashlib


def load_prompts(config):
    base = Path(__file__).parent / "prompts"
    reader_file = "reader_cited_facts.txt" if config.prompts.reader_format == "revised_cited_facts" else "reader.txt"
    return {
        "controller": Path(config.prompts.controller or base / "controller.txt").read_text(encoding="utf-8"),
        "reader": Path(config.prompts.reader or base / reader_file).read_text(encoding="utf-8"),
    }


def prompt_hashes(prompts):
    return {name: hashlib.sha256(value.encode()).hexdigest() for name, value in prompts.items()}


def messages(template, question, context):
    # Single user message also works with Mistral templates lacking system roles.
    return [{"role": "user", "content": Template(template).substitute(question=question, context=context)}]


def render_segments(segments, config, *, include_ids=False):
    lines = []
    for segment in segments:
        text = f"{segment.title}: {segment.text}" if config.include_titles and segment.title else segment.text
        lines.append(f"[{segment.id}] {text}" if include_ids else text)
    return config.separator.join(lines)


def render_paragraphs(paragraphs, config):
    return config.separator.join(
        f"{p.title}: {p.paragraph_text}" if config.include_titles and p.title else p.paragraph_text for p in paragraphs)
