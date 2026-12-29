# VIMQA experiment results

The [held-out test set](vimqa_test_manifest.json) contains 1,003 questions. The table reports answer exact match (EM) and F1 as percentages. Prompt languages are listed in controller and reader order.

| Configuration | Controller / reader | Prompts | EM | F1 | Report |
|---|---|---|---:|---:|---|
| V1 original | Mistral / Llama | EN / EN | 21.34 | 36.14 | [Original ablation](test/original_ablation/report.json) |
| V1 original | Mistral / Llama | VI / VI | 34.30 | 47.99 | [Original ablation](test/original_ablation/report.json) |
| V1 original | Qwen / Qwen | EN / EN | 18.74 | 36.35 | [Original ablation](test/original_ablation/report.json) |
| V1 original | Qwen / Qwen | VI / VI | 43.27 | 58.78 | [Original ablation](test/original_ablation/report.json) |
| V2 early stopping | Mistral / Llama | EN / EN | 21.34 | 36.14 | [Transfer](test/vimqa_test1003_transfer_report.json) |
| V2 early stopping | Qwen / Qwen | English instructions with Vietnamese output rule | 14.36 | 32.07 | [Qwen prompt experiment](test/vimqa_test1003_qwen3_4b_vi_prompt_report.json) |
| V3 early stopping and titles | Mistral / Llama | EN / EN | 24.93 | 38.95 | [Title comparison](test/origin_main_carryover/report.json) |
| V3 early stopping and titles | Mistral / Qwen | EN / VI | 47.06 | 62.54 | [Title comparison](test/origin_main_carryover/report.json) |
| V4 with cited reader | Mistral / Llama | EN / VI | 37.79 | 52.55 | [Reader localization](test/origin_main_carryover/report.json) |
| V4 with cited reader | Mistral / Llama | VI / VI | 37.19 | 51.84 | [Mistral and Llama](test/v4_vs_original_llama/report.json) |
| V4 with cited reader | Qwen / Qwen | VI / VI | 41.48 | 54.44 | [Qwen](test/v4_vs_original_qwen/report.json) |
| Vietnamese v2 R3 with exploration | Qwen / Qwen | VI / VI | 46.26 | 60.95 | [R3](test/vimqa_test1003_qwen3_4b_vi_v2_r3_report.json) |

## V1 and V4 with Vietnamese prompts

Both stages use Vietnamese instructions. V4 adds early stopping on stalled retrieval, paragraph titles and a cited reader. Each comparison uses the same question IDs and 10,000 paired bootstrap resamples with seed 42. Differences use unrounded scores.

| Controller / reader | V4 minus V1 F1, points | 95% paired interval | Per-question scores |
|---|---:|---:|---|
| Mistral / Llama | +3.85 | +0.91 to +6.81 | [CSV](test/v4_vs_original_llama/paired_questions.csv) |
| Qwen / Qwen | −4.34 | −7.65 to −0.99 | [CSV](test/v4_vs_original_qwen/paired_questions.csv) |

The Mistral/Llama runs each had two controller JSON errors. All 1,003 questions remain in each denominator. Both Qwen runs completed without inference errors. The reports distinguish explicit abstentions from invalid or truncated answers.

The [validation pilots](pilot/) include the original English V4 Mistral/Llama run on 60 questions. Full test results are still missing for V4 with English prompts in both stages on both model pairs.

## Reproduction

The [Mistral/Llama notebook](../../notebooks/run_vimqa_v4_vi_llama_kaggle.ipynb) and [Qwen notebook](../../notebooks/run_vimqa_v4_vi_qwen_kaggle.ipynb) generate the V4 exports. The two V4 comparison reports record prediction paths relative to the directory containing the extracted Kaggle exports and SHA-256 checksums for each input. The [evaluator](../../scripts/evaluate_vimqa_cited_reader.py) scores those predictions against local VIMQA labels. To reproduce both reports, set `EXPORTS` to that directory and run from the repository root.

```bash
python scripts/evaluate_vimqa_cited_reader.py --split test1003 --no-transfer-ref \
  --kaggle-bundle "$EXPORTS/vimqa_test1003_v4_vi_llama" \
  --kaggle-bundle "$EXPORTS/vimqa_test1003_v4_vi_qwen" \
  --extra-arm "orig_vi_llama=$EXPORTS/vimqa_test1003_original_ablation/orig_vi_llama/predictions.jsonl" \
  --extra-arm "cited_reader_vi_llama=$EXPORTS/vimqa_test1003_origin_main_carryover/cited_reader_vi_llama/predictions.jsonl" \
  --out results/v4_vs_original_llama

python scripts/evaluate_vimqa_cited_reader.py --split test1003 --no-transfer-ref \
  --kaggle-bundle "$EXPORTS/vimqa_test1003_v4_vi_qwen" \
  --extra-arm "orig_vi_qwen=$EXPORTS/vimqa_test1003_original_ablation/orig_vi_qwen/predictions.jsonl" \
  --out results/v4_vs_original_qwen
```
