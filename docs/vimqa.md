# VIMQA with Vietnamese Mistral and Llama prompts

**V4 improved answer F1 by 3.85 points and returned 29 more exact matches than V1 on the same 1,003 test questions.** The largest gain came on questions with two annotated supporting paragraphs. Both versions kept about one seventh of the original context. The longer V4 responses increased average time per question from 10.16 to 18.58 seconds in the recorded runs.

[Run the paired notebook](../notebooks/run_vimqa_vi_vi_kaggle.ipynb) · [Inspect the verified results and model revisions](../analysis/vimqa/vimqa_test1003_v1_v4.json)

## Answer quality

Scores are percentages. Differences are V4 minus V1 in percentage points, computed before rounding. Intervals come from 10,000 paired bootstrap samples of question IDs with seed 42.

| Metric | V1 | V4 | Difference | 95% interval |
|---|---:|---:|---:|---:|
| Answer F1 | 47.99 | 51.84 | +3.85 | +0.91 to +6.81 |
| Exact match | 34.30 | 37.19 | +2.89 | −0.10 to +5.88 |
| Exact answers | 344 | 373 | +29 | |

V4 earned more F1 credit on 229 questions, less on 182 and the same on 592. It turned 134 incorrect exact matches into correct answers and lost 105 that V1 had answered exactly. The F1 interval is entirely positive. The exact-match interval includes zero, so the evidence for an exact-match improvement is weaker. These intervals reflect question sampling within this test set. They do not measure variation across model seeds or GPU environments.

The scorer normalizes Unicode to NFC, folds case, removes punctuation and collapses whitespace. It preserves Vietnamese diacritics. Exact match compares the resulting strings. F1 measures overlap between whitespace-separated tokens, counting duplicates, and averages the score across questions. Boolean synonyms receive no special credit. For example, a response of *Manchester City* for the reference *Manchester City F.C.* earns 0.80 F1 and zero exact-match credit after normalization. V1 returned the shorter answer on question `cd38bdc9`, while V4 returned the full name.

## What changed between versions

Each question starts with ten candidate paragraphs. BGE-M3 scores individual sentences using 60% dense and 40% lexical similarity. Each pass selects scores at or above the 90th percentile. Retained sentences accumulate in source order. Mistral-7B-Instruct-v0.3 judges whether the context is sufficient and can request another search. Meta-Llama-3-8B-Instruct reads the final evidence. Both use Vietnamese instructions, greedy decoding and NF4 weights.

| Setting | [V1](../configs/itercomp_original.yaml) | [V4](../configs/itercomp_stall_stop_with_titles_revised_cited_reader.yaml) |
|---|---|---|
| Retrieval and context | Sentence bodies | Titles and sentence bodies |
| Stop condition | Answerable or five passes | Also stop if a follow-up adds no sentence IDs |
| Reader task | [Short answer](../configs/prompts/reader_vimqa_vi_v2.txt) | [Cited facts and a final answer](../configs/prompts/reader_cited_facts_vi.txt) |
| Generation limit | 64 tokens | 384 tokens |

Both use the [same Vietnamese controller prompt](../configs/prompts/controller_vi_v2.txt) and spaCy sentencizer with the original `en` tokenizer setting. The latter is a segmentation choice. The controller and reader instructions are Vietnamese in both runs. The comparison measures all the changes together. It cannot establish the separate effect of titles, stopping, citations or the longer generation limit.

## Where the gains came from

| Annotated supporting paragraphs | Questions | V1 F1 | V4 F1 | Difference |
|---|---:|---:|---:|---:|
| One | 385 | 58.18 | 59.14 | +0.95 |
| Two | 618 | 41.63 | 47.29 | +5.66 |

The two-paragraph group contributed about 3.49 of the overall 3.85 F1 points after weighting by group size. Paragraph count describes the annotations. It does not establish how many reasoning steps a question requires.

| Evidence measure | V1 | V4 |
|---|---:|---:|
| Mean supporting-paragraph recall | 92.77% | 90.08% |
| All supporting paragraphs represented | 87.14% | 81.56% |
| Mean supporting-sentence recall | 82.02% | 85.56% |
| All supporting sentences retained | 70.79% | 74.28% |

A paragraph counts as represented if any segment from it survives. A supporting sentence counts only when retained segments cover every non-whitespace character in its original span. V4 touched fewer annotated paragraphs on average but more often retained the specific sentences needed within them.

| Which version retained every annotated supporting sentence? | Questions | V1 F1 | V4 F1 |
|---|---:|---:|---:|
| Both | 637 | 54.73 | 58.87 |
| V4 only | 108 | 34.35 | 60.91 |
| V1 only | 73 | 50.40 | 19.27 |
| Neither | 185 | 31.78 | 35.19 |

V4 gained complete sentence coverage on 108 questions and lost it on 73. One loss occurred on question `0d50d86c` about the number of members in the group behind *Harder, Better, Faster, Stronger*. V1 retained all annotated evidence and answered **2**. V4 missed some evidence and abstained. Conversely, even among the 637 questions where both retained all the annotated sentences, V4 scored 4.14 F1 points higher. Extra context, titles and the reader can still affect the answer. These groups describe observed outcomes and cannot isolate their causes.

## Cost and failures

| Measure | V1 | V4 |
|---|---:|---:|
| Context tokens retained, pooled | 14.00% | 14.65% |
| Mean controller iterations | 1.53 | 1.13 |
| Mean reader output tokens | 5.11 | 159.53 |
| Mean compression plus reader time | 10.16 s | 18.58 s |
| Usable answers | 983 | 934 |
| Abstentions | 18 | 40 |
| Invalid final answer lines | — | 18 |
| Truncated responses | — | 9 |
| Controller JSON errors | 2 | 2 |

V4 stopped on no new evidence 97 times. Its reader generated about 31 times as many tokens per question. Mean end-to-end processing time increased by 83% despite fewer controller iterations. These times exclude model initialization. Retention divides the sum of compressed context tokens by the sum of original context tokens within each version. V4 includes titles in these texts. The ratio excludes instructions, citation markers added for reading and generated tokens.

Both runs kept all 1,003 questions in the denominator. Errors, abstentions and unusable final answers score zero. In 22 V4 responses the parser found a citation ID outside the selected evidence. This diagnostic can overlap other outcomes. It does not invalidate a parsed answer, and a valid sentence ID alone does not establish that the cited fact supports the answer.

## Reproduce from a checkout

Use Python 3.10 or later, a CUDA GPU, Internet access and a Hugging Face token authorized for the Mistral and Llama checkpoints. The runner pins the [VIMQA test release](https://huggingface.co/datasets/nguyenlab/vimqa/tree/90a62d96d6577fab170198fd2706f31a50524cac/data), verifies the downloaded Parquet and reconstructed input checksums, and sends only IDs, questions and candidate paragraphs to inference. Answer labels and supporting facts stay in the scoring process.

### Kaggle

1. From the repository root, create the code bundle with the command below.
2. Import the [notebook](../notebooks/run_vimqa_vi_vi_kaggle.ipynb) and attach the ZIP as a Kaggle dataset. Enable Internet, GPU and the `HF_TOKEN` secret. No separate data upload is required.
3. Run all cells. Two GPUs run the versions concurrently. One GPU runs them sequentially. Rerun the execution cell to resume while the working directory persists.

```bash
git archive --format=zip -o vimqa-code.zip HEAD configs src scripts requirements.txt requirements-gpu.txt requirements-vi.txt
```

### Command line

In a CUDA environment with PyTorch installed and `HF_TOKEN` set, run these commands from the repository root. Set `--gpus 2` to run both versions concurrently.

```bash
python -m pip install -r requirements-gpu.txt -r requirements-vi.txt
python scripts/run_vimqa.py --gpus 1 --out results/vimqa/vi_vi
```

The runner writes `report.json` and `vimqa_test1003_vi_vi.zip`. The latter contains both prediction sets and their run metadata. Keep this ZIP private. The tracked results contain aggregate measurements and hashes. New runs can vary with the GPU and software environment.

To re-score an extracted run on CPU, use the two directories containing `predictions.jsonl` and `run_metadata.json` in V1, V4 order. The scorer checks both model configurations, prompt hashes, engine source, question order and prediction checksums.

```bash
python -m pip install -r requirements-vi.txt
python scripts/run_vimqa.py --score results/vimqa/vi_vi/v1 results/vimqa/vi_vi/v4 --out results/vimqa/rescored
```

To use an existing copy of the pinned test file, append `--parquet /path/to/test-00000-of-00001.parquet` to either command. The same checksum checks apply.
