"""Prepare deterministic VIMQA inputs and local evaluation labels."""
from collections import Counter, defaultdict
import json
import random
import unicodedata

from itercomp.dataset import load_inputs, read_jsonl
from itercomp.oracle import oracle_supports
from itercomp.serialization import atomic_json, file_hash

SEED = 42
SENTENCE_SEPARATOR = " "
BOOLEAN_LABELS = frozenset(("đúng", "không"))
RELEASE_COUNTS = {"validation": 1003, "test": 1003}


def normalize(text):
    folded = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(c for c in folded if not unicodedata.category(c).startswith("P")).split())


def indexed(rows, key="id"):
    index = {}
    for row in rows:
        identifier = row[key]
        if not isinstance(identifier, str) or not identifier or identifier in index:
            raise ValueError(f"Missing or duplicate {key}: {identifier!r}")
        index[identifier] = row
    if not index:
        raise ValueError(f"No records indexed by {key}")
    return index


def read_parquet(path, expected_count):
    from pyarrow.parquet import read_table

    table = read_table(path)
    if len(table) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} rows, found {len(table)}")
    return table.to_pylist()


def write_jsonl(path, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    temp.replace(path)


def verify_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, checksum in manifest["sha256"].items():
        if file_hash(directory / name) != checksum:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    return manifest


def write_bundle(directory, files, subsets, metadata, oracle_gold=False):
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        raise FileExistsError(f"Bundle already frozen: {directory}")
    for name, rows in files.items():
        write_jsonl(directory / name, rows)
        if name.endswith("inputs.jsonl"):
            samples = load_inputs(directory / name)
            if [sample.id for sample in samples] != [row["id"] for row in rows]:
                raise ValueError(f"Input IDs or ordering changed: {name}")
    if oracle_gold:
        oracle_supports(directory / "gold.jsonl", load_inputs(directory / "inputs.jsonl"))
    for name, ids in subsets.items():
        atomic_json(directory / name, ids)
    manifest = {**metadata, "seed": SEED,
                "subsets": {name: len(ids) for name, ids in subsets.items()},
                "sha256": {name: file_hash(directory / name) for name in (*files, *subsets)}}
    atomic_json(directory / "manifest.json", manifest)
    return manifest


def stratified_ids(rows, size, stratum, *, balanced=False, seed=SEED):
    """Seeded samples in release order, representing every nonempty stratum when possible."""
    if not 0 < size <= len(rows):
        raise ValueError(f"Invalid subset size {size} for {len(rows)} questions")
    groups = defaultdict(list)
    for row in rows:
        groups[stratum(row)].append(row["id"])
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    for values in groups.values():
        rng.shuffle(values)
    if balanced:
        weights = dict.fromkeys(keys, 1)
    else:
        weights = {key: len(groups[key]) for key in keys}
    counts = Counter()
    chosen = set()
    for _ in range(size):
        key = min((key for key in keys if groups[key]),
                  key=lambda key: counts[key] / weights[key])
        chosen.add(groups[key].pop())
        counts[key] += 1
    return [row["id"] for row in rows if row["id"] in chosen]


def vimqa_context_length(row):
    return sum(len(sentence) for paragraph in row["context"]["sentences"] for sentence in paragraph)


def vimqa_row(row, official_gold, cutoff):
    if any(row[key] != official_gold[key] for key in ("id", "question", "answer", "supporting_facts")):
        raise ValueError(f"VIMQA gold_only metadata differs: {row['id']}")
    context = row["context"]
    titles = context["title"]
    if len(titles) != 10 or len(set(titles)) != 10 or len(context["sentences"]) != 10:
        raise ValueError(f"Expected ten distinct candidate titles: {row['id']}")
    title_ids = {title: idx for idx, title in enumerate(titles)}
    annotations = row["supporting_facts"]
    support = {(title_ids[title], idx) for title, idx in
               zip(annotations["title"], annotations["sent_id"], strict=True)}
    supporting = {idx for idx, _ in support}
    if len(supporting) not in (1, 2) or any(
            sent_idx < 0 or sent_idx >= len(context["sentences"][idx])
            or not context["sentences"][idx][sent_idx].strip()
            for idx, sent_idx in support):
        raise ValueError(f"Invalid VIMQA supporting facts: {row['id']}")

    paragraphs, offsets = [], []
    for idx, sentences in enumerate(context["sentences"]):
        body = SENTENCE_SEPARATOR.join(sentences)
        paragraphs.append({"idx": idx, "title": titles[idx], "paragraph_text": body})
        cursor = 0
        for sent_idx, sentence in enumerate(sentences):
            end = cursor + len(sentence)
            offsets.append({"paragraph_idx": idx, "original_sentence_idx": sent_idx,
                            "start_char": cursor, "end_char": end})
            cursor = end + len(SENTENCE_SEPARATOR)
    official_context = official_gold["context"]
    official = [(title, SENTENCE_SEPARATOR.join(sentences)) for title, sentences in
                zip(official_context["title"], official_context["sentences"], strict=True)]
    reconstructed = [(p["title"], p["paragraph_text"]) for p in paragraphs if p["idx"] in supporting]
    if official != reconstructed:
        raise ValueError(f"VIMQA gold_only content or order differs: {row['id']}")

    sample = {key: row[key] for key in ("id", "question")} | {"paragraphs": paragraphs}
    raw_chars = vimqa_context_length(row)
    gold = {**sample, "paragraphs": [{**p, "is_supporting": p["idx"] in supporting} for p in paragraphs],
            "answer": row["answer"], "supporting_sentences": sorted(support),
            "exact_gold_title_set": sorted(titles[idx] for idx in supporting),
            "canonical_boolean": normalize(row["answer"]) in BOOLEAN_LABELS,
            "labeled_paragraphs": len(supporting), "raw_context_chars": raw_chars,
            "length_band": "short" if raw_chars <= cutoff else "long"}
    return sample, gold, {"id": row["id"], "sentences": offsets}


def vimqa_subsets(gold, pilot_size=60, dry_size=10):
    if not 1 <= dry_size <= pilot_size:
        raise ValueError("Dry-run size must be between one and the pilot size")
    pilot = stratified_ids(gold, pilot_size,
                           lambda row: (row["canonical_boolean"], row["labeled_paragraphs"], row["length_band"]),
                           balanced=True)
    by_question = defaultdict(list)
    for row in gold:
        by_question[normalize(row["question"])].append(row)
    duplicate = next((group[:2] for group in by_question.values() if len(group) > 1), ())
    boolean = next((row for row in gold if row["canonical_boolean"]), None)
    multi = next((row for row in gold if max(Counter(idx for idx, _ in row["supporting_sentences"]).values(), default=0) > 1), None)
    preferred = [row["id"] for row in (*duplicate, boolean, multi) if row is not None]
    chosen = set(list(dict.fromkeys([*preferred, *pilot]))[:dry_size])
    return {"pilot_ids.json": pilot, "dry_run_ids.json": [row["id"] for row in gold if row["id"] in chosen]}


def bundle_indices(directory):
    gold = indexed(read_jsonl(directory / "gold.jsonl"))
    return gold, indexed(read_jsonl(directory / "sentence_map.jsonl"))
