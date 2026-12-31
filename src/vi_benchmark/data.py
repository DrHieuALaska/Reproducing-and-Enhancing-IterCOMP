"""Build the exact VIMQA test inputs. Only the Oracle selector receives support flags."""
from hashlib import sha256
import json
from pathlib import Path

from itercomp.dataset import load_inputs

REVISION = "90a62d96d6577fab170198fd2706f31a50524cac"
URL = f"https://huggingface.co/datasets/nguyenlab/vimqa/resolve/{REVISION}/data/test-00000-of-00001.parquet"
PARQUET_SHA256 = "7073151393be3e468729bc59de1d4b5f40f337f6fdfc2826f5bb5130cd33b2df"
INPUT_SHA256 = "3aff7c911474e096973f2a4181530b5dbb8489515401e0de8bf6a0fc14ea9c17"
COUNT = 1003


def convert(row):
    context = row["context"]
    titles = context["title"]
    if len(titles) != 10 or len(set(titles)) != 10:
        raise ValueError(f"Expected ten distinct candidate titles for {row['id']}")
    paragraphs, offsets = [], []
    for idx, (title, sentences) in enumerate(zip(titles, context["sentences"], strict=True)):
        paragraphs.append({"idx": idx, "title": title, "paragraph_text": " ".join(sentences)})
        cursor = 0
        for number, text in enumerate(sentences):
            end = cursor + len(text)
            offsets.append({"paragraph_idx": idx, "original_sentence_idx": number,
                            "start_char": cursor, "end_char": end})
            cursor = end + 1

    facts = row["supporting_facts"]
    support = {(titles.index(t), n) for t, n in zip(facts["title"], facts["sent_id"], strict=True)}
    if not support or any(n < 0 or n >= len(context["sentences"][i]) for i, n in support):
        raise ValueError(f"Invalid supporting facts for {row['id']}")
    sample = {"id": row["id"], "question": row["question"], "paragraphs": paragraphs}
    labels = {"paragraphs": paragraphs, "answer": row["answer"], "support": support, "sentences": offsets}
    return sample, labels


def prepare(directory, parquet=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if parquet is None:
        import requests
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        content = response.content
    else:
        content = Path(parquet).read_bytes()
    if sha256(content).hexdigest() != PARQUET_SHA256:
        raise ValueError("Unexpected VIMQA release. Check the test Parquet file.")

    lines, labels = [], {}
    for row in pq.read_table(pa.BufferReader(content)).to_pylist():
        sample, gold = convert(row)
        lines.append(json.dumps(sample, ensure_ascii=False, separators=(",", ":")))
        labels[sample["id"]] = gold
    data = ("\n".join(lines) + "\n").encode()
    if len(labels) != COUNT or sha256(data).hexdigest() != INPUT_SHA256:
        raise ValueError("Question order or input content differs from the original test run")
    path = directory / "inputs.jsonl"
    path.write_bytes(data)
    load_inputs(path)  # Strictly reject any extra fields before invoking inference.
    return path, labels


def oracle_file(inputs, labels):
    """Give only the Oracle selector paragraph flags, never the reference answer."""
    from itercomp.dataset import read_jsonl

    path = inputs.with_name("oracle_support.jsonl")
    with path.open("w", encoding="utf-8") as stream:
        for sample in read_jsonl(inputs):
            support = {idx for idx, _ in labels[sample["id"]]["support"]}
            for paragraph in sample["paragraphs"]:
                paragraph["is_supporting"] = paragraph["idx"] in support
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    return path
