"""Run VIMQA baselines, custom V1 or custom V4, or compare their exported predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from itercomp.artifacts import compression_contract, source_hash
from itercomp.config import load_config
from itercomp.dataset import read_jsonl
from itercomp.experiment import merge_runs
from itercomp.prompt_builder import load_prompts, prompt_hashes
from itercomp.serialization import atomic_json, file_hash
from vi_benchmark import data, metrics

BASELINES = ("raw", "oracle")
JOBS = {"baselines": BASELINES, "v1": ("v1",), "v4": ("v4",)}
PROFILES = {
    "v1": ("itercomp_original.yaml", "reader_vimqa_vi_v2.txt"),
    "v4": ("itercomp_stall_stop_with_titles_revised_cited_reader.yaml", "reader_cited_facts_vi.txt"),
}


def profile(version):
    base, reader = PROFILES["v1" if version in BASELINES else version]
    prompts = ROOT / "configs/prompts"
    pins = load_config(ROOT / "configs" / PROFILES["v4"][0])
    overrides = {
        "profile": f"VIMQA {version.upper()} Mistral / Llama VI-VI",
        "prompts": {"controller": str(prompts / "controller_vi_v2.txt"), "reader": str(prompts / reader)},
        "itercomp": {"full_rankings": False},
    }
    if version in BASELINES:
        overrides["profile"] = f"VIMQA {version} / Llama VI"
    else:
        overrides["decomposition"] = {"strategy": "vi_sentencizer", "language": "vi"}
    for role in ("embedding", "controller", "reader"):
        overrides[role] = {"revision": getattr(pins, role).revision}
    return load_config(ROOT / "configs" / base, overrides)


def run_version(version, config, inputs, directory, gpu, *, ids=None, oracle=None):
    """Use separate processes so the encoder and controller release VRAM before reading."""
    method = version if version in BASELINES else "itercomp"
    if (method == "oracle") != (oracle is not None):
        raise ValueError("Only Oracle requires paragraph labels")
    if ids is not None:
        version = f"{version}-part{gpu}"
        ids_file = inputs.parent / f"{version}.json"
        atomic_json(ids_file, ids)
    directory.mkdir(parents=True, exist_ok=True)
    config_path = inputs.parent / f"{version}.yaml"
    config_path.write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")
    compression = directory / "compression"
    for stage in ("compress", "read"):
        cmd = [sys.executable, "-u", "scripts/run_experiment.py", "--stage", stage, "--resume",
               "--config", str(config_path), "--inputs", str(inputs),
               "--output-dir", str(compression if stage == "compress" else directory)]
        cmd += ["--method", method]
        if ids is not None:
            cmd += ["--sample-ids", str(ids_file)]
        if stage == "compress" and method == "oracle":
            cmd += ["--oracle-gold", str(oracle)]
        if stage == "read":
            cmd += ["--compression-results", str(compression / "compression_results.jsonl")]
        log = directory.parent / f"{version}-{stage}.log"
        print(f"{version} · {stage} on GPU {gpu}", flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1")
        with log.open("a", encoding="utf-8") as stream, subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace") as job:
            for line in job.stdout:
                stream.write(line)
                if line.startswith(stage + " "):
                    count, _, total = line.split()[1].partition("/")
                    if count.isdigit() and (int(count) % 50 == 0 or count in ("1", total)):
                        print(f"{version} · {stage} {count}/{total}", flush=True)
                        stream.flush()
            if job.wait():
                stream.flush()
                tail = log.read_text(encoding="utf-8").splitlines()[-15:]
                raise RuntimeError(f"{version} {stage} failed. See {log}\n" + "\n".join(tail))


def evaluate(directory, config, labels, method="itercomp"):
    """Validate the full inference contract, including prompt identity, before pairing."""
    path = directory / "predictions.jsonl"
    meta = json.loads((directory / "run_metadata.json").read_text(encoding="utf-8"))
    identity = meta["identity"]
    hashes = prompt_hashes(load_prompts(config))
    contract = compression_contract(config, method, hashes)
    if (meta["status"] != "complete" or meta["output_sha256"] != file_hash(path)
            or identity["dataset_sha256"] != data.INPUT_SHA256 or identity["selected_ids"] != list(labels)
            or identity["stage"] != "read" or identity["method"] != method or identity["compression_contract"] != contract
            or identity["reader_source_sha256"] != source_hash()
            or identity["reader"] != asdict(config.reader) or identity["reader_prompt_sha256"] != hashes["reader"]
            or identity.get("reader_format", "answer_only") != config.prompts.reader_format):
        raise ValueError(f"Unexpected dataset, configuration, source or checksum in {directory}")
    scores = []
    for (rid, gold), row in zip(labels.items(), read_jsonl(path), strict=True):
        if row["id"] != rid or row["method"] != method:
            raise ValueError(f"Expected {method} prediction for {rid}")
        score = metrics.score(row, gold)
        if method in BASELINES:
            support = {idx for idx, _ in gold["support"]}
            paragraphs = [p for p in gold["paragraphs"] if method == "raw" or p["idx"] in support]
            if (row["controller_llm_calls"] or row["segment_catalog"] or row["selected_evidence_ids"]
                    or row["predicted_support_idxs"] != [p["idx"] for p in paragraphs]
                    or row["compressed_context"] != "\n".join(p["paragraph_text"] for p in paragraphs)):
                raise ValueError(f"Unexpected {method} context for {rid}")
            # Whole paragraphs have no segment IDs. Verify coverage before crediting it.
            score.update(sentence_recall=1.0, all_support_sentences=True)
        scores.append(score)
    if all(s["outcome"] == "error" for s in scores):
        raise ValueError(f"All questions failed in {directory}. Inspect errors.jsonl.")
    summary = metrics.summarize(scores)
    if method in BASELINES:
        hashes = {"reader": hashes["reader"]}
    summary.update(segmentation=config.decomposition.strategy if method == "itercomp" else None,
                   prompt_sha256=hashes, predictions_sha256=meta["output_sha256"],
                   reader_format=config.prompts.reader_format, reader_max_new_tokens=config.reader.max_new_tokens,
                   titles_in_context=config.context.include_titles)
    if method == "itercomp":
        summary.update(stall_policy=config.itercomp.stall_policy, titles_in_retrieval=config.embedding.include_titles)
    return summary, scores


def report_runs(directories, configs, labels):
    arms, scores = {}, {}
    for name, directory in directories.items():
        method = name if name in BASELINES else "itercomp"
        arms[name], scores[name] = evaluate(directory, configs[name], labels, method)
    version = next((name for name in scores if name in PROFILES), None)
    config = configs[version or next(iter(scores))]
    roles = ("embedding", "controller", "reader") if version else ("reader",)
    models = {role: {k: getattr(getattr(config, role), k) for k in ("model_id", "revision")} for role in roles}
    report = {
        "dataset": "nguyenlab/vimqa", "split": "test", "n": len(labels), "revision": data.REVISION,
        "inputs_sha256": data.INPUT_SHA256, "engine_sha256": source_hash(), "models": models, "arms": arms,
    }
    if len(scores) > 1:
        report.update(bootstrap_reps=10000, seed=42)
        for a, b in (("raw", "oracle"), ("v1", "v4"), ("raw", "v1"), ("raw", "v4"),
                     ("v1", "oracle"), ("v4", "oracle")):
            if a in scores and b in scores:
                report[f"{b}_minus_{a}"] = metrics.compare(scores[a], scores[b])
    if {"v1", "v4"} <= scores.keys():
        report["breakdown"] = metrics.breakdown(scores["v1"], scores["v4"])
    return report


def export(output, directories, job):
    archive = output / f"vimqa_test1003_{job}.zip"
    with ZipFile(archive.with_suffix(".tmp"), "w", ZIP_DEFLATED) as bundle:
        bundle.write(output / "report.json", f"{job}_report.json")
        for version, folder in directories.items():
            for name in ("predictions.jsonl", "run_metadata.json", "resolved_config.yaml", "errors.jsonl",
                         "compression/run_metadata.json"):
                path = folder / name
                if path.is_file():
                    bundle.write(path, f"{version}/{name}")
            for metadata in sorted(folder.glob("shards/*/run_metadata.json")):
                bundle.write(metadata, f"{version}/{metadata.relative_to(folder).as_posix()}")
    archive.with_suffix(".tmp").replace(archive)
    print(f"Private run archive saved to {archive}")


def run_job(configs, inputs, labels, output, gpus):
    """Run one baseline per GPU or partition a single IterCOMP run in release order."""
    work = output / "checkpoints"
    directories = {name: work / name for name in configs}
    with ThreadPoolExecutor(max_workers=gpus) as pool:
        if gpus == 1 or "oracle" in configs:
            oracle = data.oracle_file(inputs, labels) if "oracle" in configs else None
            jobs = [pool.submit(run_version, name, cfg, inputs, directories[name], i % gpus,
                                oracle=oracle if name == "oracle" else None)
                    for i, (name, cfg) in enumerate(configs.items())]
            for job in jobs:
                job.result()
            return directories

        (name, cfg), = configs.items()
        ids = list(labels)
        mid = (len(ids) + 1) // 2
        shards = [work / f"{name}-part{i}" for i in range(2)]
        jobs = [pool.submit(run_version, name, cfg, inputs, shards[i], i, ids=part)
                for i, part in enumerate((ids[:mid], ids[mid:]))]
        for job in jobs:
            job.result()

    # Keep resumable shards intact. Rebuild the combined export in fresh scratch space.
    merged = inputs.parent / name
    merge_runs([path / "predictions.jsonl" for path in shards], merged)
    copyfile(shards[0] / "resolved_config.yaml", merged / "resolved_config.yaml")
    for shard in shards:
        for stage, source in (("compress", shard / "compression"), ("read", shard)):
            target = merged / "shards" / f"{shard.name}-{stage}"
            target.mkdir(parents=True)
            copyfile(source / "run_metadata.json", target / "run_metadata.json")
    return {name: merged}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job", choices=JOBS)
    mode.add_argument("--score", type=Path, help="Directory containing extracted raw, oracle, v1 and v4 folders")
    parser.add_argument("--out", type=Path, help="Directory for checkpoints, report and download")
    parser.add_argument("--parquet", type=Path, help="Local copy of the pinned VIMQA test Parquet")
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    output = (args.out or ROOT / "results/vimqa" / (args.job or "comparison")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = JOBS[args.job] if args.job else (*BASELINES, *PROFILES)
    configs = {name: profile(name) for name in names}
    with TemporaryDirectory(prefix="vimqa-") as temp:
        inputs, labels = data.prepare(Path(temp), args.parquet)
        print(f"Verified {len(labels)} test inputs · {data.INPUT_SHA256}", flush=True)
        if args.score:
            directories = {name: args.score / name for name in names}
        else:
            directories = run_job(configs, inputs, labels, output, args.gpus)
        report = report_runs(directories, configs, labels)
        atomic_json(output / "report.json", report)
        for version, arm in report["arms"].items():
            print(f"{version.upper()} · EM {arm['answer_em']:.2%} · F1 {arm['answer_f1']:.2%} · {arm['outcomes']}")
        if args.job:
            export(output, directories, args.job)


if __name__ == "__main__":
    main()
