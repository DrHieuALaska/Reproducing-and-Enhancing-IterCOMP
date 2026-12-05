"""Structured-context IterCOMP: re-render a saved compressed context for the reader.

The compression stage (encoder, controller, selected sentences) is left exactly
as it was. Only the text that fills the reader prompt's $context changes:

* titles: group the selected sentences by source paragraph and put the
  paragraph title on its own line, so sentences such as "It is celebrated ..."
  or "She also won ..." keep the entity they refer to;
* order: "source" keeps the input paragraph/sentence order (the original
  rendering); "iteration" sorts by the pass that first retrieved a sentence,
  then by that pass's dual score, so hop-1 evidence tends to precede hop-2.

Condition A (no titles, source order) reproduces the saved compressed_context
character for character; that is checked before any reader is loaded.

The stop policy (stall_policy=stop) selects exactly the same sentences, and a
stalled pass adds none, so every condition renders identically on a saved
original trace and on its stop replay.

This file deliberately lives outside src/itercomp: the compression contract
hashes every module there.
"""
from dataclasses import dataclass

SENTENCE_SEPARATOR = "\n"
GROUP_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class Condition:
    name: str
    titles: bool
    order: str          # "source" or "iteration"
    raw: bool = False   # condition R: full documents instead of the compressed selection
    description: str = ""


CONDITIONS = {
    "A": Condition("A", False, "source", description="baseline: source order, no titles (original rendering)"),
    "B": Condition("B", True, "source", description="titles, paragraphs grouped, source order"),
    "C": Condition("C", False, "iteration", description="no titles, sentences ordered by retrieval pass then dual score"),
    "D": Condition("D", True, "iteration", description="titles, paragraph groups ordered by retrieval pass then dual score"),
    "R": Condition("R", True, "source", raw=True, description="control: raw documents with titles"),
}


class FormatError(ValueError):
    """The saved record cannot be rendered consistently."""


def title_line(title):
    return f"[{title}]"


def _catalog(record):
    catalog = record["segment_catalog"]
    position = {s["id"]: i for i, s in enumerate(catalog)}
    if len(position) != len(catalog):
        raise FormatError(f"{record['id']}: duplicate sentence IDs in segment_catalog")
    return {s["id"]: s for s in catalog}, position


def _selected(record, catalog, position):
    selected = record["selected_evidence_ids"]
    if len(set(selected)) != len(selected) or not set(selected) <= catalog.keys():
        raise FormatError(f"{record['id']}: invalid selected_evidence_ids")
    return sorted(selected, key=position.__getitem__)


def retrieval_keys(record):
    """Map sentence ID -> (first pass that added it, -dual score in that pass).

    Passes without a full ranking contribute a score of 0, so ties fall back to
    source order in the caller."""
    keys = {}
    for step in record.get("iteration_trace") or []:
        dual = {e["id"]: e["dual"] for e in step.get("ranked_evidence") or []}
        for sid in step["new_evidence_ids"]:
            if sid not in keys:
                keys[sid] = (step["iteration"], -dual.get(sid, 0.0))
    return keys


def _ordered(record, catalog, position, order):
    selected = _selected(record, catalog, position)
    if order == "source":
        return selected
    if order != "iteration":
        raise FormatError(f"unknown order: {order}")
    keys = retrieval_keys(record)
    missing = [s for s in selected if s not in keys]
    if missing:
        raise FormatError(f"{record['id']}: selected sentences never added by any pass: {missing}")
    return sorted(selected, key=lambda s: (*keys[s], position[s]))


def _groups(record, catalog, position, order):
    """Paragraph groups: [(paragraph_idx, [sentence IDs in source order])], in group order."""
    selected = _selected(record, catalog, position)
    members = {}
    for sid in selected:
        members.setdefault(catalog[sid]["paragraph_idx"], []).append(sid)
    if order == "source":
        group_key = {p: position[ids[0]] for p, ids in members.items()}
    elif order == "iteration":
        keys = retrieval_keys(record)
        missing = [s for s in selected if s not in keys]
        if missing:
            raise FormatError(f"{record['id']}: selected sentences never added by any pass: {missing}")
        # A group ranks by its best sentence: earliest pass, then highest dual score.
        group_key = {p: min((*keys[s], position[s]) for s in ids) for p, ids in members.items()}
    else:
        raise FormatError(f"unknown order: {order}")
    return [(p, members[p]) for p in sorted(members, key=group_key.__getitem__)]


def ordered_ids(record, order):
    """Selected sentence IDs in the order a no-title condition renders them."""
    catalog, position = _catalog(record)
    return _ordered(record, catalog, position, order)


def render_compressed(record, titles, order):
    catalog, position = _catalog(record)
    if not titles:
        return SENTENCE_SEPARATOR.join(catalog[s]["text"] for s in _ordered(record, catalog, position, order))
    blocks = []
    for _, ids in _groups(record, catalog, position, order):
        lines = [catalog[s]["text"] for s in ids]
        title = catalog[ids[0]]["title"]
        if title:
            lines.insert(0, title_line(title))
        blocks.append(SENTENCE_SEPARATOR.join(lines))
    return GROUP_SEPARATOR.join(blocks)


def render_raw(paragraphs, titles=True):
    """Full documents in input order; paragraphs are input rows' {"title", "paragraph_text"}."""
    if not titles:
        return SENTENCE_SEPARATOR.join(p["paragraph_text"] for p in paragraphs)
    blocks = [(f"{title_line(p['title'])}{SENTENCE_SEPARATOR}" if p["title"] else "") + p["paragraph_text"]
              for p in paragraphs]
    return GROUP_SEPARATOR.join(blocks)


def render(record, condition, paragraphs=None):
    """Context text for one saved IterCOMP record under a condition (name or Condition)."""
    condition = CONDITIONS[condition] if isinstance(condition, str) else condition
    if condition.raw:
        if paragraphs is None:
            raise FormatError("condition R needs the input paragraphs")
        return render_raw(paragraphs, condition.titles)
    return render_compressed(record, condition.titles, condition.order)


def check_baseline(record):
    """Condition A must equal the saved compressed_context exactly."""
    rendered = render_compressed(record, titles=False, order="source")
    if rendered != record["compressed_context"]:
        raise FormatError(f"{record['id']}: condition A does not reproduce the saved compressed_context")
    return rendered
