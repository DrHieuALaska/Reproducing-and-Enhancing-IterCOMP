"""Run or re-score the two Vietnamese Mistral/Llama profiles on VIMQA test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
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
from itercomp.prompt_builder import load_prompts, prompt_hashes
from itercomp.serialization import atomic_json, file_hash
from vi_benchmark import data, metrics

PROFILES = {
    "v1": ("itercomp_original.yaml", "reader_vimqa_vi_v2.txt"),
    "v4": ("itercomp_stall_stop_with_titles_revised_cited_reader.yaml", "reader_cited_facts_vi.txt"),
}


def profile(version):
    base, reader = PROFILES[version]
    prompts = ROOT / "configs/prompts"
    pins = load_config(ROOT / "configs" / PROFILES["v4"][0])
    overrides = {
        "profile": f"VIMQA {version.upper()} Mistral / Llama VI-VI",
        "prompts": {"controller": str(prompts / "controller_vi_v2.txt"), "reader": str(prompts / reader)},
        "itercomp": {"full_rankings": False},
    }
    for role in ("embedding", "controller", "reader"):
        overrides[role] = {"revision": getattr(pins, role).revision}
    return load_config(ROOT / "configs" / base, overrides)


def run_version(version, config, inputs, directory, gpu):
    """Use separate processes so the encoder and controller release VRAM before reading."""
    directory.mkdir(parents=True, exist_ok=True)
    config_path = inputs.parent / f"{version}.yaml"
    config_path.write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")
    compression = directory / "compression"
    for stage in ("compress", "read"):
        cmd = [sys.executable, "-u", "scripts/run_experiment.py", "--stage", stage, "--resume",
               "--config", str(config_path), "--inputs", str(inputs),
               "--output-dir", str(compression if stage == "compress" else directory)]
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


def evaluate(directory, config, labels):
    """Validate the full inference contract, including prompt identity, before pairing."""
    path = directory / "predictions.jsonl"
    meta = json.loads((directory / "run_metadata.json").read_text(encoding="utf-8"))
    identity = meta["identity"]
    hashes = prompt_hashes(load_prompts(config))
    contract = compression_contract(config, "itercomp", hashes)
    if (meta["status"] != "complete" or meta["output_sha256"] != file_hash(path)
            or identity["dataset_sha256"] != data.INPUT_SHA256 or identity["selected_ids"] != list(labels)
            or identity["method"] != "itercomp" or identity["compression_contract"] != contract
            or identity["reader_source_sha256"] != source_hash()
            or identity["reader"] != asdict(config.reader) or identity["reader_prompt_sha256"] != hashes["reader"]
            or identity.get("reader_format", "answer_only") != config.prompts.reader_format):
        raise ValueError(f"Unexpected dataset, configuration, source or checksum in {directory}")
    scores = []
    for (rid, gold), row in zip(labels.items(), read_jsonl(path), strict=True):
        if row["id"] != rid or row["method"] != "itercomp":
            raise ValueError(f"Expected IterCOMP prediction for {rid}")
        scores.append(metrics.score(row, gold))
    if all(s["outcome"] == "error" for s in scores):
        raise ValueError(f"All questions failed in {directory}. Inspect errors.jsonl.")
    summary = metrics.summarize(scores)
    summary.update(prompt_sha256=hashes, predictions_sha256=meta["output_sha256"],
                   reader_format=config.prompts.reader_format, reader_max_new_tokens=config.reader.max_new_tokens,
                   stall_policy=config.itercomp.stall_policy, titles_in_context=config.context.include_titles,
                   titles_in_retrieval=config.embedding.include_titles)
    return summary, scores


def report_runs(directories, configs, labels):
    arms, scores = {}, {}
    for version in PROFILES:
        arms[version], scores[version] = evaluate(directories[version], configs[version], labels)
    models = {role: {k: getattr(getattr(configs["v1"], role), k) for k in ("model_id", "revision")}
              for role in ("embedding", "controller", "reader")}
    return {
        "dataset": "nguyenlab/vimqa", "split": "test", "n": len(labels), "revision": data.REVISION,
        "inputs_sha256": data.INPUT_SHA256, "engine_sha256": source_hash(), "models": models,
        "arms": arms, "bootstrap_reps": 10000, "seed": 42,
        "v4_minus_v1": metrics.compare(scores["v1"], scores["v4"]),
        "breakdown": metrics.breakdown(scores["v1"], scores["v4"]),
    }


def export(output, directories):
    archive = output / "vimqa_test1003_vi_vi.zip"
    with ZipFile(archive.with_suffix(".tmp"), "w", ZIP_DEFLATED) as bundle:
        bundle.write(output / "report.json", "report.json")
        for version, folder in directories.items():
            for name in ("predictions.jsonl", "run_metadata.json", "resolved_config.yaml", "errors.jsonl",
                         "compression/run_metadata.json"):
                path = folder / name
                if path.is_file():
                    bundle.write(path, f"{version}/{name}")
    archive.with_suffix(".tmp").replace(archive)
    print(f"Private run archive saved to {archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/vimqa/vi_vi")
    parser.add_argument("--parquet", type=Path, help="Use a local copy of the pinned VIMQA test Parquet")
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    parser.add_argument("--score", type=Path, nargs=2, metavar=("V1_DIR", "V4_DIR"),
                        help="Only score previously exported prediction directories")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configs = {version: profile(version) for version in PROFILES}
    with TemporaryDirectory(prefix="vimqa-") as temp:
        inputs, labels = data.prepare(Path(temp), args.parquet)
        print(f"Verified {len(labels)} test inputs · {data.INPUT_SHA256}", flush=True)
        if args.score:
            directories = dict(zip(PROFILES, args.score, strict=True))
        else:
            directories = {v: output / v for v in PROFILES}
            with ThreadPoolExecutor(max_workers=args.gpus) as pool:
                jobs = [pool.submit(run_version, v, configs[v], inputs, directories[v], i % args.gpus)
                        for i, v in enumerate(PROFILES)]
                for job in jobs:
                    job.result()
        report = report_runs(directories, configs, labels)
    atomic_json(output / "report.json", report)
    for version, arm in report["arms"].items():
        print(f"{version.upper()} · EM {arm['answer_em']:.2%} · F1 {arm['answer_f1']:.2%} · {arm['outcomes']}")
    if not args.score:
        export(output, directories)


if __name__ == "__main__":
    main()
