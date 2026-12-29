# IterCOMP V1 and V4 on VIMQA

The [test report](../analysis/vimqa/vimqa_test1003_v1_v4.json) covers the same 1,003 held-out questions in every run. Scores below are percentages using normalized answer text, before mapping Boolean synonyms. Errors count as zero.

| Version | Controller / reader | Prompt language, both stages | F1 | Exact match | Errors |
|---|---|---|---:|---:|---:|
| V1 | Mistral / Llama | English | 36.14 | 21.34 | 0 |
| V1 | Qwen / Qwen | English | 36.35 | 18.74 | 0 |
| V1 | Mistral / Llama | Vietnamese | 47.99 | 34.30 | 2 |
| V4 | Mistral / Llama | Vietnamese | 51.84 | 37.19 | 2 |
| V1 | Qwen / Qwen | Vietnamese | 58.78 | 43.27 | 0 |
| V4 | Qwen / Qwen | Vietnamese | 54.44 | 41.48 | 0 |

With Vietnamese prompts, V4 changed F1 by **+3.85 points** for Mistral/Llama (95% paired bootstrap interval +0.91 to +6.81) and **−4.34 points** for Qwen (−7.65 to −0.99). The two errors in each Vietnamese Mistral/Llama run were invalid controller JSON. The report includes evidence recall, token counts, runtime, checkpoint revisions, prompt hashes and 10,000 bootstrap resamples with seed 42.

**Separate control.** The earlier V4 run `cited_reader_vi_llama` used an English Mistral controller and a Vietnamese Llama reader. It scored 52.55 F1 and 37.79 exact match. The fully Vietnamese run is `v4_vi_llama`. There is no full English-only V4 comparison here.

## What changed

- [V1](../configs/itercomp_original.yaml) scores sentence bodies, omits titles from context and uses an answer-only reader with a 64-token limit.
- [V4](../configs/itercomp_stall_stop_with_titles_revised_cited_reader.yaml) scores and shows titles, stops when a pass adds no sentences and asks for cited facts followed by the answer within 384 tokens.

Both use BGE-M3, the 90th percentile filter and at most five passes. Mistral-7B-Instruct-v0.3 controls retrieval for Meta-Llama-3-8B-Instruct. Qwen3-4B-Instruct-2507 handles both stages in the Qwen runs. Both versions share the [Vietnamese controller](../configs/prompts/controller_vi_v2.txt). The [V1 reader](../configs/prompts/reader_vimqa_vi_v2.txt) and [V4 reader](../configs/prompts/reader_cited_facts_vi.txt) use different output formats.

## Reproduce the runs

Use Python 3.10 or newer from the repository root. If the prepared bundles already exist under `data/raw/vi/vimqa`, skip preparation. Otherwise use the default and gold_only Parquet files from [nguyenlab/vimqa](https://huggingface.co/datasets/nguyenlab/vimqa/tree/90a62d96d6577fab170198fd2706f31a50524cac) at revision `90a62d96d6577fab170198fd2706f31a50524cac`. Prepare validation first to fix the context length cutoff.

```bash
python -m pip install -r requirements-vi.txt -e .
release=/path/to/vimqa-release
data=data/raw/vi/vimqa
python scripts/prepare_vimqa.py --split validation \
  --qa "$release/data/validation-00000-of-00001.parquet" \
  --gold-only "$release/gold_only/validation-00000-of-00001.parquet" \
  --output "$data/validation"
python scripts/prepare_vimqa.py --split test \
  --qa "$release/data/test-00000-of-00001.parquet" \
  --gold-only "$release/gold_only/test-00000-of-00001.parquet" \
  --validation-bundle "$data/validation" --output "$data/test"
```

Compare the generated manifests with the [validation](../analysis/vimqa/vimqa_validation_manifest.json) and [test](../analysis/vimqa/vimqa_test_manifest.json) references. Only inputs and validation pilot IDs go to Kaggle. Keep labels and sentence maps local.

```bash
mkdir -p results/vimqa
git archive --format=zip -o results/vimqa/itercomp_origin_main.zip 9af8287 \
  configs src scripts requirements.txt requirements-gpu.txt pyproject.toml
archive="$PWD/results/vimqa/vimqa_inputs.zip"
(cd data/raw/vi/vimqa && zip "$archive" validation/inputs.jsonl validation/pilot_ids.json test/inputs.jsonl)
```

Attach both ZIPs on Kaggle. Enable a GPU, Internet and the `HF_TOKEN` secret with access to the model repositories, including the Llama reference tokenizer. Set `MODE = "test1003"` in all three notebooks. V1 defaults to the 60-question validation pilot.

1. [V1 with all four model and language combinations](../notebooks/run_vimqa_original_ablation_kaggle.ipynb)
2. [V4 with Vietnamese Mistral/Llama](../notebooks/run_vimqa_v4_vi_llama_kaggle.ipynb)
3. [V4 with Vietnamese Qwen](../notebooks/run_vimqa_v4_vi_qwen_kaggle.ipynb)

## Score downloaded exports

The scorer accepts ZIPs or extracted folders. The last bundle supplies the historical mixed-language control and can be omitted for the six runs above. The historical control is an archived export, separate from the three notebooks.

```bash
python scripts/evaluate_vimqa_cited_reader.py --split test1003 \
  --kaggle-bundle ~/Downloads/vimqa_test1003_original_ablation.zip \
  --kaggle-bundle ~/Downloads/vimqa_test1003_v4_vi_llama \
  --kaggle-bundle ~/Downloads/vimqa_test1003_v4_vi_qwen \
  --kaggle-bundle ~/Downloads/vimqa_test1003_origin_main_carryover \
  --out results/vimqa/test1003
```

The evaluator checks prediction IDs and verifies input and prediction checksums when run metadata is present. It writes `report.json` and `paired_questions.csv`. Keep the CSV, labels and full model outputs local. Only the aggregate report and manifests are tracked.
