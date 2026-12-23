# Working on MuSiQue IterCOMP

## Project baseline

- Use [the titled stop + revised non-compact cited reader](configs/itercomp_stall_stop_with_titles_revised_cited_reader.yaml) as the final baseline. It pins the BGE-M3 encoder, Mistral controller, and Llama reader. It scores each sentence with its title, shows titles in retained context, and uses sentence IDs for reader citations.
- `stop` ends compression when a follow-up retrieval adds no new sentence IDs. Keep the established P90, source-order accumulation, and five-pass cap for comparisons. The original profile is `configs/itercomp_original.yaml`. The title-enabled answer-only reader remains available as a matched control.
- For each comparison, record the split, checkpoint revisions, prompts, and the component that changed. Use matched question IDs and report answer scores, evidence coverage, errors, and token or runtime costs when available.

## Where to work

- `src/itercomp/` contains the retrieval, controller, reader, configuration, and artifact code. Prompt templates live in `src/itercomp/prompts/`.
- `scripts/run_experiment.py` runs compression and reading as separate stages or together. `scripts/evaluate_run.py` scores predictions and writes diagnostics. `scripts/score_sentence_support.py` scores retained sentence sets against the verified calibration labels.
- `benchmark.py` prepares the splits and implements the answer and paragraph metrics. `diagnostics.py` analyzes traces. See [architecture](docs/architecture.md) and [reproduction notes](docs/reproduction_notes.md) for implementation details.

## Data and evidence

- Preserve the splits and question order in `data/benchmark/manifest.json`. `smoke` has 30 questions, `calibration` has 150, and the held-out `evaluation` split has 2,417. Use calibration for tuning and evaluation for the held-out comparison.
- Ordinary inference uses the split’s `inputs.jsonl`. Keep gold answers, supporting-paragraph labels, decompositions, gold bridge entities, and verified sentences outside model prompts. The explicitly labeled oracle and other gold-assisted analyses are separate conditions.
- `data/benchmark/calibration/sentence_labels_v3.jsonl` covers calibration only. Use `--titles-in-context` with the sentence scorer for runs that actually deliver titles in the retained context. A hop requires every sentence in one accepted evidence set, plus its title where the label requires it. Keep unresolved hops outside verified-evidence denominators. See the [sentence-label audit](docs/calibration_sentence_labels_title_audit.md) for definitions and counts.
- Report both answer and paragraph scores from `gold.jsonl` and verified sentence evidence scores from `sentence_labels_v3.jsonl` for calibration runs.
- Preserve sentence IDs, exact source offsets, and source ordering when changing prompts or retrieval. Paragraph-level support metrics measure paragraph coverage. Use sentence-level labels for claims about specific supporting sentences.

## Kaggle and run artifacts

- Use `notebooks/run_itercomp_original_full_evaluation_kaggle.ipynb` for the original reproduction and `notebooks/run_stop_titles_revised_cited_reader_full_evaluation_kaggle.ipynb` for the final baseline on all 2,417 evaluation questions. Use the CLI for calibration.
- Keep notebooks thin and repo-backed. Use Kaggle’s `HF_TOKEN` secret for gated model access. Keep credentials, model weights, and run outputs outside version control.
- Preserve existing results. Resume with the same inputs, settings, and subset. Use a fresh output directory when any of those change or when retrying failed questions separately.

## Local validation

Run from the repository root using Python 3.10 or newer. Use synthetic fixtures and mocks for local software tests. Run real-model inference on a GPU in Kaggle or Colab.

```sh
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m unittest -v
```

For notebook edits, validate the notebook format and the Python cells. When the setup or runner changes, exercise the affected path with a repo ZIP or folder and mock models. Report which checks used mocks when sharing results.
