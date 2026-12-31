# IterCOMP on MuSiQue-Ans

This repository contains the original local IterCOMP reproduction and the final `stop_titled_revised_non_compact_reader` baseline. Both use BGE-M3 for sentence retrieval, Mistral for compression decisions, and Llama for answering. The final baseline stops when a follow-up adds no sentence IDs, uses paragraph titles in retrieval and context, and asks the reader to cite retained facts before returning its answer.

| Run | Calibration EM / F1 (150) | Held-out EM / F1 (2,417) |
|---|---:|---:|
| Original reproduction | 10.00 / 13.96 | 12.78 / 17.80 |
| Final baseline | 18.67 / 25.74 | 16.63 / 24.61 |

See the [final takeaway](output/final_takeaway.md) for the ablations, sentence-level evidence analysis, and cost comparison. The [saved metrics](analysis/final_baseline_results.json) identify the source archives and reports.

For Vietnamese experiments, see the [VIMQA results and setup](docs/vimqa.md). The three Kaggle notebooks cover [Raw and Oracle](notebooks/run_vimqa_raw_oracle_full_evaluation_kaggle.ipynb), [Original IterCOMP](notebooks/run_vimqa_itercomp_original_full_evaluation_kaggle.ipynb) and [Titled stop + revised non-compact cited reader](notebooks/run_vimqa_stop_titles_revised_cited_reader_full_evaluation_kaggle.ipynb).

## Full-evaluation notebooks

| Notebook | Configuration |
|---|---|
| [Original IterCOMP reproduction](notebooks/run_itercomp_original_full_evaluation_kaggle.ipynb) | [Original configuration](configs/itercomp_original.yaml) |
| [Titled stop + revised non-compact cited reader](notebooks/run_stop_titles_revised_cited_reader_full_evaluation_kaggle.ipynb) | [Final configuration](configs/itercomp_stall_stop_with_titles_revised_cited_reader.yaml) |

Attach this repository as a ZIP or folder in Kaggle, enable a GPU and internet access, and supply the `HF_TOKEN` Kaggle secret for gated model access. Both notebooks run all 2,417 evaluation questions and export predictions, metadata, metrics and diagnostics. Use the same inputs, settings and output directory to resume. The final notebook can also read the historical `evaluation_stop_with_titles_24843d9441f7.zip` contexts and compare its answers against the archived answer-only reader without recompressing.

The CLI is also available on a GPU machine with the inference dependencies and approved model access:

```sh
python -m pip install -r requirements-gpu.txt
python scripts/run_experiment.py --stage both --config configs/itercomp_stall_stop_with_titles_revised_cited_reader.yaml --split evaluation --output-dir results/final_evaluation --resume
python scripts/evaluate_run.py --gold data/benchmark/evaluation/gold.jsonl --predictions results/final_evaluation/predictions.jsonl --out results/final_evaluation/reports
```

## Data and evidence

The [manifest](data/benchmark/manifest.json) freezes 30 smoke, 150 calibration, and 2,417 held-out evaluation questions. Ordinary inference uses `inputs.jsonl`. Use `gold.jsonl` to score answer and paragraph metrics. The [verified sentence labels](data/benchmark/calibration/sentence_labels_v3.jsonl) cover calibration only.

```sh
python scripts/score_sentence_support.py --predictions results/final_calibration/predictions.jsonl --titles-in-context --out results/final_calibration/sentence_support.json
```

See the [architecture](docs/architecture.md), [reproduction notes](docs/reproduction_notes.md), and [sentence-label audit](docs/calibration_sentence_labels_title_audit.md) for implementation and scoring details.

## Local tests

```sh
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m unittest -v
```

Local tests use synthetic inputs and mock backends. GPU runs use model weights, credentials and result files stored outside version control.
