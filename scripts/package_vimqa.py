"""Package only the working-tree code needed by the three VIMQA Kaggle notebooks."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "requirements.txt", "requirements-gpu.txt", "requirements-vi.txt",
    "scripts/run_experiment.py", "scripts/run_vimqa.py",
    "configs/itercomp_llama_mistral.yaml", "configs/itercomp_original.yaml",
    "configs/itercomp_stall_stop.yaml", "configs/itercomp_stall_stop_with_titles.yaml",
    "configs/itercomp_stall_stop_with_titles_revised_cited_reader.yaml",
    "configs/prompts/controller_vi_v2.txt", "configs/prompts/reader_vimqa_vi_v2.txt",
    "configs/prompts/reader_cited_facts_vi.txt",
)


def package(destination):
    files = [ROOT / name for name in FILES]
    for module in ("itercomp", "vi_benchmark"):
        files.extend((ROOT / "src" / module).rglob("*.py"))
    manifest = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination.with_suffix(".tmp"), "w") as archive:
        for path in sorted(files):
            name = path.relative_to(ROOT).as_posix()
            content = path.read_bytes()
            manifest[name] = sha256(content).hexdigest()
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
        archive.writestr(ZipInfo("vimqa-code.json"), json.dumps(manifest, sort_keys=True))
    destination.with_suffix(".tmp").replace(destination)
    print(destination)


if __name__ == "__main__":
    package(ROOT / "results/vimqa/vimqa-custom-code.zip")
