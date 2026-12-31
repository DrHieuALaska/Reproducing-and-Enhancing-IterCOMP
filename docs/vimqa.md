# VIMQA with Vietnamese prompts

**Titled stop + revised non-compact cited reader (V4) scored 52.85 F1 on 1,003 test questions**, 5.06 points above Original IterCOMP (V1) and 4.37 above Raw. Both IterCOMP versions used the same [Vietnamese sentence splitter](../src/itercomp/vi_sentencizer.py). Raw and Oracle each ran once because they use whole paragraphs.

## Three independent Kaggle notebooks

| Notebook | What runs | Download |
|---|---|---|
| [Raw and Oracle](../notebooks/run_vimqa_raw_oracle_full_evaluation_kaggle.ipynb) | Llama reads all ten paragraphs for Raw and only the annotated supporting paragraphs for Oracle. | `vimqa_test1003_baselines.zip` |
| [Original IterCOMP (V1)](../notebooks/run_vimqa_itercomp_original_full_evaluation_kaggle.ipynb) | Retrieve sentence bodies and generate a short answer. | `vimqa_test1003_v1.zip` |
| [Titled stop + revised non-compact cited reader (V4)](../notebooks/run_vimqa_stop_titles_revised_cited_reader_full_evaluation_kaggle.ipynb) | Include titles, stop on stalled retrieval and generate cited facts before answering. | `vimqa_test1003_v4.zip` |

1. From the repository root, run `python scripts/package_vimqa.py` with Python 3.10 or newer. This builds `results/vimqa/vimqa-custom-code.zip` from the working tree. It contains the runner, source code, configurations, prompts, requirements and a file checksum manifest.
2. Attach this same ZIP as a private Kaggle input to each notebook, either zipped or unpacked. Upload only one copy per notebook. Enable Internet and one or two GPUs. Set the Kaggle secret `HF_TOKEN` with access to Meta-Llama-3-8B-Instruct and, for V1 and V4, Mistral-7B-Instruct-v0.3.
3. Choose **Run All** in any order. Each notebook fetches the [pinned VIMQA test split](https://huggingface.co/datasets/nguyenlab/vimqa/tree/90a62d96d6577fab170198fd2706f31a50524cac/data) and verifies the Parquet checksum, question order and input checksum.
4. Save the indicated ZIP from its output folder in `/kaggle/working`. Each archive contains a summary, predictions, configuration and run metadata. Keep the archives private because the predictions include source text.

On one GPU, Raw and Oracle run sequentially. On two GPUs, each takes one GPU. Each IterCOMP notebook uses one GPU for the whole split or two GPUs for disjoint subsets of 502 and 501 questions. The [runner](../scripts/run_vimqa.py) verifies the subsets and restores release order before scoring. Compression and reading use separate processes so the models can release GPU memory between stages.

Rerun the execution cell with the same settings and GPU count to resume while the checkpoint directory is available. A fresh Kaggle session needs its own checkpoints. A result ZIP is for analysis and excludes intermediate compression data. The custom splitter is now a built-in option, which changes the engine checksum. Keep earlier checkpoints with their original code. The MuSiQue profiles still default to spaCy.

### Compare new runs locally

Extract the three result ZIPs into `results/vimqa/combined/` so it contains `raw/`, `oracle/`, `v1/` and `v4/`. From the same checkout that built the code ZIP, run the following commands. Scoring needs no GPU.

```sh
python -m pip install -r requirements-vi.txt
python scripts/run_vimqa.py --score results/vimqa/combined --out results/vimqa/comparison
```

The resulting `results/vimqa/comparison/report.json` includes paired differences and evidence breakdowns. For a local GPU run, install `requirements-gpu.txt` as well and use `python scripts/run_vimqa.py --job v1 --gpus 1`. The other jobs are `baselines` and `v4`. All modes accept `--parquet PATH` for a local copy of the same pinned test file.

## Reference results

The [verified aggregate](../analysis/vimqa/vimqa_test1003_v1_v4.json) comes from the earlier completed sentencizer comparison. It preserves the original prediction checksums, engine and code bundle identifiers, prompt hashes and model revisions. Rechecking the split reproduced all four summary scores. The new splitter matched the saved sentence IDs, text, titles and offsets for all 34,750 segments in each IterCOMP run across 10,030 candidate paragraphs. Raw and Oracle contexts also matched the intended whole paragraphs on every question.

| Method | Exact matches | EM | F1 | Context retained | Seconds per question |
|---|---:|---:|---:|---:|---:|
| Raw | 344 | 34.30 | 48.48 | 100.00% | 1.71 |
| Oracle | 474 | 47.26 | 61.51 | 19.33% | 0.87 |
| Original IterCOMP (V1) | 338 | 33.70 | 47.79 | 14.02% | 10.32 |
| Titled stop + revised non-compact cited reader (V4) | 382 | 38.09 | 52.85 | 14.66% | 19.64 |

Oracle uses annotated paragraph flags to isolate the relevant paragraphs. It measures reader performance with privileged selection. The reader never sees gold answers. Ordinary inference gets only question IDs, questions and candidate paragraphs. The [data adapter](../src/vi_benchmark/data.py) creates a separate flags file exclusively for Oracle compression.

Context retention divides total retained context tokens by total full-context tokens within each method, before adding citation IDs. V4 includes titles in both counts. Time includes compression and reading per question and excludes model initialization. Hardware and scheduling affect the timings. V4 generated about 161 reader tokens per question compared with 5 for V1.

### What changes from Original IterCOMP to the titled stop and cited reader configuration

Both versions use BGE-M3 with 60% dense and 40% lexical similarity, keep candidates at or above the 90th percentile and accumulate evidence in source order. Mistral-7B-Instruct-v0.3 uses the same [Vietnamese controller prompt](../configs/prompts/controller_vi_v2.txt). Meta-Llama-3-8B-Instruct answers in Vietnamese. The controller and reader use greedy decoding with NF4 weights.

| Setting | [Original IterCOMP (V1)](../configs/itercomp_original.yaml) | [Titled stop + revised non-compact cited reader (V4)](../configs/itercomp_stall_stop_with_titles_revised_cited_reader.yaml) |
|---|---|---|
| Retrieval and context | Sentence bodies | Titles and sentence bodies |
| Stop condition | Answerable or five passes | Also stop when a follow-up adds no new sentence IDs |
| Reader instruction | [Short answer](../configs/prompts/reader_vimqa_vi_v2.txt) | [Cited facts and final answer](../configs/prompts/reader_cited_facts_vi.txt) |
| Generation limit | 64 tokens | 384 tokens |

The VIMQA runner applies Vietnamese prompts, fixed checkpoint revisions and `vi_sentencizer` with language `vi` to both profiles. The splitter handles abbreviations, numbering and short fragments while preserving the original character offsets. Released sentence boundaries serve as the reference for evidence scoring. Raw and Oracle use the same answer-only reader as V1.

### Interpreting the differences

| Paired comparison | F1 difference in points | 95% paired bootstrap interval |
|---|---:|---:|
| V1 − Raw | −0.69 | [−3.33, +1.90] |
| V4 − Raw | +4.37 | [+1.39, +7.35] |
| V4 − V1 | +5.06 | [+2.13, +8.02] |
| Oracle − V4 | +8.66 | [+5.76, +11.57] |

V1 retained 14.02% of the context and scored slightly below Raw. Its paired interval includes zero. V4 improved over V1 on 246 questions, declined on 176 and tied on 581. The gain was larger for the 618 questions with two supporting paragraphs (+7.37 points) than for the 385 with one (+1.36 points). The annotations describe paragraph count, which can differ from the number of reasoning steps.

| Evidence measure | V1 | V4 |
|---|---:|---:|
| Mean supporting-paragraph recall | 93.07% | 89.63% |
| All supporting paragraphs represented | 87.74% | 80.76% |
| Mean supporting-sentence recall | 81.52% | 84.48% |
| All supporting sentences retained | 69.59% | 72.38% |

A paragraph counts when any of its segments survives. A supporting sentence counts only when selected segments cover every non-whitespace character in its original span. V4 covered fewer supporting paragraphs but retained complete supporting sentences more often. V4 alone retained every supporting sentence on 110 questions, while V1 alone did so on 82. The comparison changes titles, stopping behavior, instructions and token limits together, so the gain cannot be attributed to a single change.

The [scorer](../src/vi_benchmark/metrics.py) normalizes Unicode to NFC, folds case, removes punctuation and collapses whitespace while preserving Vietnamese diacritics. EM compares normalized strings. F1 measures whitespace-token overlap with multiplicity, averaged over all questions. Only the parsed final answer counts for V4. The paired bootstrap resamples matching question IDs 10,000 times with seed 42. The custom splitter was selected after examining this test split, so these comparisons are descriptive.

Raw had 48 abstentions and Oracle had 5. V1 had 19 abstentions and 2 errors. V4 had 40 abstentions, 19 invalid answer lines, 6 truncated outputs and 2 errors. Each of these outcomes scored zero and remained in the denominator. V4 also produced 22 responses containing unknown citation IDs, tracked separately from answer scoring.
