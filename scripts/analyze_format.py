"""Structured-context IterCOMP: offline statistics and condition comparison (CPU only).

offline  -- why the context format may matter, from a saved run and its gold
            file, without any model:
    python scripts/analyze_format.py offline \
        --artifacts data/raw/original_dev/predictions.jsonl \
        --gold data/benchmark/evaluation/gold.jsonl --out analysis/structured_context_offline_dev.json

compare  -- score reader runs of several conditions against a baseline, with
            paired bootstrap intervals and an exact McNemar test:
    python scripts/analyze_format.py compare --gold data/benchmark/calibration/gold.jsonl \
        --runs A=<root>/A/predictions.jsonl B=<root>/B/predictions.jsonl ... \
        --baseline A --reference <archived baseline predictions.jsonl> \
        --stop-artifacts <stop run or replay predictions.jsonl> --out analysis/structured_context_calibration.json

breakdown -- EM and abstention of each condition on subgroups of the baseline
            context (dangling anaphors, paragraph count, gold coverage, whether
            iteration order fixes the hop order), plus how many answers change:
    python scripts/analyze_format.py breakdown \
        --artifacts data/raw/original_dev/predictions.jsonl --gold data/benchmark/evaluation/gold.jsonl \
        --runs A=... B=... C=... D=... --out analysis/structured_context_dev_breakdown.json

--reference checks that the baseline run reproduces archived answers
(hypothesis H4). --stop-artifacts adds the total LLM token cost of each
condition when combined with stall_policy=stop (controller tokens of the stop
run plus the condition's reader tokens).
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import answer_scores, hops, normalize, read_jsonl  # noqa: E402
from itercomp.serialization import atomic_json  # noqa: E402
import format_context as fc  # noqa: E402

ANAPHOR = re.compile(r"^(He|She|It|They|His|Her|Its|Their|This|These|The (album|film|band|company|city|song|"
                     r"team|group|town|river|book|show|series|station|club|building|game|novel|school|"
                     r"university|church|village))\b")


def pct(part, whole):
    return 100.0 * part / whole if whole else None


# ---------------------------------------------------------------- offline
def offline_stats(artifacts, gold):
    gold = {g["id"]: g for g in gold}
    n = sentences = anaphors = dangling = 0
    paragraphs = ctx_chars = title_chars = ctx_tokens = 0
    chain = Counter()
    for row in artifacts:
        if row.get("error") or not row.get("iteration_trace"):
            continue
        n += 1
        catalog = {s["id"]: s for s in row["segment_catalog"]}
        selected = row["selected_evidence_ids"]
        by_paragraph = {}
        for sid in fc.ordered_ids(row, "source"):
            by_paragraph.setdefault(catalog[sid]["paragraph_idx"], []).append(catalog[sid])
        paragraphs += len(by_paragraph)
        for members in by_paragraph.values():
            for s in members:
                sentences += 1
                if s["sentence_idx"] > 0 and ANAPHOR.match(s["text"]):
                    anaphors += 1
                    if not any(o["sentence_idx"] < s["sentence_idx"] for o in members):
                        dangling += 1
        a = fc.render(row, "A")
        ctx_chars += len(a)
        title_chars += len(fc.render(row, "B")) - len(a)
        ctx_tokens += row.get("compressed_context_tokens") or 0

        decomposition = gold[row["id"]].get("question_decomposition") or []
        hop_paragraphs = [d["paragraph_support_idx"] for d in decomposition]
        if not hop_paragraphs or len(set(hop_paragraphs)) != len(hop_paragraphs):
            continue
        hop = len(hop_paragraphs)
        positions = {}
        for order in ("source", "iteration"):
            ids = fc.ordered_ids(row, order)
            first = {}
            for i, sid in enumerate(ids):
                first.setdefault(catalog[sid]["paragraph_idx"], i)
            positions[order] = [first.get(p) for p in hop_paragraphs]
        if None in positions["source"]:
            continue  # chain incomplete in the context
        chain[(hop, "n")] += 1
        for order, pos in positions.items():
            chain[(hop, order)] += pos == sorted(pos)
    overhead = title_chars / ctx_chars if ctx_chars else None
    hops_seen = sorted({h for h, _ in chain})
    total = sum(chain[(h, "n")] for h in hops_seen)
    return {
        "samples": n,
        "selected_sentences": sentences,
        "anaphor_sentences": anaphors, "anaphor_pct": pct(anaphors, sentences),
        "dangling_anaphor_sentences": dangling, "dangling_anaphor_pct": pct(dangling, sentences),
        "paragraphs_per_sample": paragraphs / n if n else None,
        "title_overhead_char_ratio": overhead,
        "mean_context_tokens": ctx_tokens / n if n else None,
        "estimated_title_tokens": overhead * ctx_tokens / n if n and overhead is not None else None,
        "chain_order": {
            **{str(h): {"n": chain[(h, "n")], "random_pct": 100.0 / math.factorial(h),
                        "source_pct": pct(chain[(h, "source")], chain[(h, "n")]),
                        "iteration_pct": pct(chain[(h, "iteration")], chain[(h, "n")])} for h in hops_seen},
            "all": {"n": total,
                    "source_pct": pct(sum(chain[(h, "source")] for h in hops_seen), total),
                    "iteration_pct": pct(sum(chain[(h, "iteration")] for h in hops_seen), total)},
        },
        "notes": ["Anaphors are detected with a simple regular expression: an estimate.",
                  "Title overhead is measured in characters and converted with the mean token/character ratio.",
                  "Chain order: share of samples whose gold paragraphs appear as hop 1, hop 2, ... in the context."],
    }


# ---------------------------------------------------------------- compare
def load_predictions(path):
    rows = {}
    for row in read_jsonl(path):
        if row["id"] in rows:
            raise ValueError(f"Duplicate prediction {row['id']} in {path}")
        rows[row["id"]] = row
    return rows


def contains_answer(context, gold_row):
    text = f" {normalize(context or '')} "
    return any(f" {normalize(a)} " in text for a in [gold_row["answer"], *gold_row.get("answer_aliases", [])]
               if normalize(a))


def score(rows, gold):
    out = {}
    for rid, p in rows.items():
        g = gold[rid]
        em, f1 = answer_scores(p["predicted_answer"], [g["answer"], *g["answer_aliases"]])
        tokens = [p.get(k) for k in ("controller_input_tokens", "controller_output_tokens",
                                      "reader_input_tokens", "reader_output_tokens")]
        out[rid] = {"em": em, "f1": f1, "hop": hops(g), "abstain": not p["predicted_answerable"],
                    "ctx": p.get("compressed_context_tokens"), "raw": p.get("raw_context_tokens"),
                    "reader_in": p.get("reader_input_tokens"), "reader_out": p.get("reader_output_tokens"),
                    "llm": sum(tokens) if all(t is not None for t in tokens) else None}
    return out


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summary(scores, ids, stop_controller=None):
    rs = [scores[i] for i in ids]
    raw = sum(r["raw"] for r in rs if r["raw"] and r["ctx"] is not None)
    result = {"n": len(rs), "em": 100 * mean(r["em"] for r in rs), "f1": 100 * mean(r["f1"] for r in rs),
              "abstain": sum(r["abstain"] for r in rs),
              "context_tokens": mean(r["ctx"] for r in rs),
              "weighted_compression_ratio": sum(r["ctx"] for r in rs if r["raw"] and r["ctx"] is not None) / raw if raw else None,
              "reader_input_tokens": mean(r["reader_in"] for r in rs),
              "total_llm_tokens": mean(r["llm"] for r in rs)}
    if stop_controller is not None:
        result["total_llm_tokens_with_stop"] = mean(
            stop_controller[i] + scores[i]["reader_in"] + scores[i]["reader_out"] for i in ids
            if i in stop_controller and scores[i]["reader_in"] is not None)
    return result


def bootstrap(diffs, repeats, seed, chunk=500):
    """95% percentile interval of the mean paired difference, in points."""
    import numpy as np
    rng = np.random.default_rng(seed)
    values = np.asarray(diffs, dtype=float)
    n = len(values)
    means = np.concatenate([values[rng.integers(0, n, size=(min(chunk, repeats - start), n))].mean(axis=1)
                            for start in range(0, repeats, chunk)])
    low, high = np.percentile(means, [2.5, 97.5])
    return [100 * float(low), 100 * float(high)]


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(base, other, ids, repeats, seed):
    d_em = [other[i]["em"] - base[i]["em"] for i in ids]
    d_f1 = [other[i]["f1"] - base[i]["f1"] for i in ids]
    gained = sum(base[i]["em"] == 0 and other[i]["em"] == 1 for i in ids)
    lost = sum(base[i]["em"] == 1 and other[i]["em"] == 0 for i in ids)
    return {"delta_em": 100 * mean(d_em), "delta_em_ci95": bootstrap(d_em, repeats, seed),
            "delta_f1": 100 * mean(d_f1), "delta_f1_ci95": bootstrap(d_f1, repeats, seed + 1),
            "em_gained": gained, "em_lost": lost, "mcnemar_p": mcnemar_exact(gained, lost),
            "abstain_to_answer": sum(base[i]["abstain"] and not other[i]["abstain"] for i in ids),
            "answer_to_abstain": sum(not base[i]["abstain"] and other[i]["abstain"] for i in ids)}


def compare(runs, gold_rows, baseline, reference=None, stop_artifacts=None, repeats=10000, seed=0):
    gold = {g["id"]: g for g in gold_rows}
    predictions = {name: load_predictions(path) for name, path in runs.items()}
    if baseline not in predictions:
        raise ValueError(f"Baseline {baseline} is not among the runs")
    ids = sorted(predictions[baseline])
    for name, rows in predictions.items():
        if sorted(rows) != ids:
            raise ValueError(f"Run {name} covers different IDs than the baseline")
        if not set(rows) <= gold.keys():
            raise ValueError(f"Run {name} has IDs outside the gold file")
    scores = {name: score(rows, gold) for name, rows in predictions.items()}
    stop_controller = None
    if stop_artifacts:
        stop_controller = {r["id"]: r["controller_input_tokens"] + r["controller_output_tokens"]
                           for r in read_jsonl(stop_artifacts) if r["id"] in gold}
    hop_ids = {}
    for i in ids:
        hop_ids.setdefault(str(scores[baseline][i]["hop"]), []).append(i)
    base = scores[baseline]
    # Baseline refusals where the answer string was in the baseline context.
    refusal_group = [i for i in ids if base[i]["abstain"]
                     and contains_answer(predictions[baseline][i].get("compressed_context"), gold[i])]
    result = {"baseline": baseline, "n": len(ids), "bootstrap_repeats": repeats, "conditions": {}}
    for name in predictions:
        s = scores[name]
        entry = {"overall": summary(s, ids, stop_controller),
                 "by_hop": {h: summary(s, hop, stop_controller) for h, hop in sorted(hop_ids.items())},
                 "baseline_refusals_with_answer_in_context": {
                     "n": len(refusal_group),
                     "now_answered": sum(not s[i]["abstain"] for i in refusal_group),
                     "now_em": sum(s[i]["em"] for i in refusal_group)}}
        if name != baseline:
            entry["vs_baseline"] = paired(base, s, ids, repeats, seed)
            entry["vs_baseline_by_hop"] = {h: paired(base, s, hop, repeats, seed) for h, hop in sorted(hop_ids.items())}
        result["conditions"][name] = entry
    if reference:
        archived = load_predictions(reference)
        common = [i for i in ids if i in archived]
        same = sum(archived[i]["predicted_answer"] == predictions[baseline][i]["predicted_answer"]
                   and archived[i]["predicted_answerable"] == predictions[baseline][i]["predicted_answerable"]
                   for i in common)
        result["baseline_reproduces_reference"] = {"compared": len(common), "identical": same,
                                                   "differs": len(common) - same}
    return result


# -------------------------------------------------------------- breakdown
def sample_features(row, gold_row):
    """Per-sample properties of the baseline context that each format targets."""
    catalog = {s["id"]: s for s in row["segment_catalog"]}
    by_paragraph = {}
    for sid in fc.ordered_ids(row, "source"):
        by_paragraph.setdefault(catalog[sid]["paragraph_idx"], []).append(catalog[sid])
    dangling = any(s["sentence_idx"] > 0 and ANAPHOR.match(s["text"])
                   and not any(o["sentence_idx"] < s["sentence_idx"] for o in members)
                   for members in by_paragraph.values() for s in members)
    supporting = {p["idx"] for p in gold_row["paragraphs"] if p.get("is_supporting")}
    hop_paragraphs = [d["paragraph_support_idx"] for d in gold_row.get("question_decomposition") or []]
    chain = None
    if hop_paragraphs and len(set(hop_paragraphs)) == len(hop_paragraphs) and set(hop_paragraphs) <= set(by_paragraph):
        chain = {}
        for order in ("source", "iteration"):
            first = {}
            for i, sid in enumerate(fc.ordered_ids(row, order)):
                first.setdefault(catalog[sid]["paragraph_idx"], i)
            pos = [first[p] for p in hop_paragraphs]
            chain[order] = pos == sorted(pos)
    return {"dangling": dangling, "paragraphs": len(by_paragraph),
            "all_support": supporting <= set(by_paragraph), "chain": chain}


def breakdown(artifacts, runs, gold_rows, baseline="A"):
    """EM/abstention of every condition on subgroups defined by the baseline context."""
    gold = {g["id"]: g for g in gold_rows}
    predictions = {name: load_predictions(path) for name, path in runs.items()}
    scores = {name: score(rows, gold) for name, rows in predictions.items()}
    features = {r["id"]: sample_features(r, gold[r["id"]]) for r in read_jsonl(artifacts)
                if r["id"] in gold and not r.get("error") and r.get("iteration_trace")}
    ids = sorted(set(features) & set(predictions[baseline]))

    def chain_group(f):
        c = f["chain"]
        if c is None:
            return "chain_incomplete"
        return {(True, True): "chain_kept", (False, True): "chain_fixed_by_iteration",
                (True, False): "chain_broken_by_iteration", (False, False): "chain_wrong_both"}[(c["source"], c["iteration"])]

    groupings = {
        "dangling_anaphor": lambda f: "yes" if f["dangling"] else "no",
        "paragraphs_in_context": lambda f: "<=6" if f["paragraphs"] <= 6 else ("7-9" if f["paragraphs"] <= 9 else ">=10"),
        "all_supporting_paragraphs": lambda f: "yes" if f["all_support"] else "no",
        "chain_order": chain_group,
    }
    result = {"baseline": baseline, "n": len(ids), "groupings": {}}
    for gname, key in groupings.items():
        groups = {}
        for i in ids:
            groups.setdefault(key(features[i]), []).append(i)
        result["groupings"][gname] = {
            label: {name: {"em": 100 * mean(s[i]["em"] for i in members),
                           "abstain_pct": 100 * mean(s[i]["abstain"] for i in members),
                           **({"em_gained": sum(scores[baseline][i]["em"] == 0 and s[i]["em"] == 1 for i in members),
                               "em_lost": sum(scores[baseline][i]["em"] == 1 and s[i]["em"] == 0 for i in members)}
                              if name != baseline else {})}
                    for name, s in scores.items()} | {"n": len(members)}
            for label, members in sorted(groups.items())}
    # How much the answers move between formats, beyond the net score.
    base = predictions[baseline]
    result["answer_changes"] = {
        name: {"answered_both": sum(base[i]["predicted_answerable"] and rows[i]["predicted_answerable"] for i in ids),
               "answered_both_different_answer": sum(
                   base[i]["predicted_answerable"] and rows[i]["predicted_answerable"]
                   and normalize(base[i]["predicted_answer"]) != normalize(rows[i]["predicted_answer"]) for i in ids),
               "any_change": sum(base[i]["predicted_answerable"] != rows[i]["predicted_answerable"]
                                 or normalize(base[i]["predicted_answer"]) != normalize(rows[i]["predicted_answer"])
                                 for i in ids)}
        for name, rows in predictions.items() if name != baseline}
    return result


def parse_runs(items):
    runs = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path or name in runs:
            raise ValueError(f"Expected unique NAME=path, got {item!r}")
        runs[name] = path
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    off = sub.add_parser("offline")
    off.add_argument("--artifacts", required=True)
    off.add_argument("--gold", required=True)
    off.add_argument("--out")
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("--gold", required=True)
    cmp_.add_argument("--runs", nargs="+", required=True, help="NAME=predictions.jsonl")
    cmp_.add_argument("--baseline", default="A")
    cmp_.add_argument("--reference")
    cmp_.add_argument("--stop-artifacts")
    cmp_.add_argument("--bootstrap", type=int, default=10000)
    cmp_.add_argument("--seed", type=int, default=0)
    cmp_.add_argument("--out")
    brk = sub.add_parser("breakdown")
    brk.add_argument("--artifacts", required=True, help="baseline run with segment_catalog and iteration_trace")
    brk.add_argument("--gold", required=True)
    brk.add_argument("--runs", nargs="+", required=True, help="NAME=predictions.jsonl")
    brk.add_argument("--baseline", default="A")
    brk.add_argument("--out")
    args = parser.parse_args(argv)
    if args.command == "offline":
        result = offline_stats(read_jsonl(args.artifacts), list(read_jsonl(args.gold)))
    elif args.command == "breakdown":
        result = breakdown(args.artifacts, parse_runs(args.runs), list(read_jsonl(args.gold)), args.baseline)
    else:
        result = compare(parse_runs(args.runs), list(read_jsonl(args.gold)), args.baseline, args.reference,
                         args.stop_artifacts, args.bootstrap, args.seed)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        atomic_json(args.out, result)
    print(text)


if __name__ == "__main__":
    main()
