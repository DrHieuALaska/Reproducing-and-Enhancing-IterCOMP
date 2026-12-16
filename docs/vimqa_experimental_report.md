# Stall-Aware IterCOMP on VIMQA

*Experimental report for review · 10 December 2026*

## Abstract

This study evaluated whether stall-aware IterCOMP transfers to Vietnamese multi-hop question answering on VIMQA. The held-out evaluation paired three conditions on all 1,003 official test questions. Raw used all ten candidate paragraphs, IterCOMP + stop used selected sentences, and Oracle used the annotated supporting paragraphs. All three conditions used the same pinned Llama-3 reader and original abstention prompt. IterCOMP increased macro answer F1 from **33.83% to 36.14%** (paired difference **+2.31 points**, 95% confidence interval **[+0.16, +4.42]**) while retaining **16.10%** of pooled context tokens. It met the prespecified criterion of a lower confidence bound above −2.00 F1 points and at most 50% pooled retention. After whole-answer Boolean mapping, F1 rose from 38.01% to 48.00%. Compression reduced reader-stage time from 2.01 to 0.85 seconds per question, while controller and encoder work brought the combined stages to 6.08 seconds and total LLM tokens to 1.007× Raw. Oracle reached 46.94% raw F1. The results support answer quality and reader-context savings on this fixed-pool benchmark. They also identify a remaining evidence gap and substantial controller overhead. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json)

## 1. Study objective and design

IterCOMP is a training-free prompt compressor for multi-hop question answering. It retrieves evidence at sentence level, asks a controller whether the evidence suffices, and uses any follow-up question to select further evidence from the original candidate pool. The evaluated reproduction adds a stopping rule for a follow-up pass that contributes no new evidence. The experiment asked whether this system can retain answer quality while removing most of a Vietnamese reader's context. VIMQA offers a fixed pool of Wikipedia paragraphs and sentence-level supporting-fact annotations. [IterCOMP paper](https://aclanthology.org/2026.acl-long.1559/) · [VIMQA paper](https://aclanthology.org/2022.lrec-1.700/) · [Experiment protocol](vietnamese_benchmarks.md)

The study used a 10-question validation dry run, a fixed 60-question validation pilot, and all **1,003 held-out test questions**. The pilot sampled across canonical Boolean status, the number of labeled supporting paragraphs, and raw context length. The held-out split included 302 Boolean references (248 `đúng`, 54 `không`) and 701 other answers. There were 385 questions with one labeled paragraph and 618 with two. Context-length strata used the validation median of 4,677 source characters, excluding titles and inserted separators. Each arm processed the same question IDs and candidate order. The release was pinned to `90a62d96d6577fab170198fd2706f31a50524cac`. The reconstructed Oracle matched the official `gold_only` paragraph text and order on all 1,003 validation rows and all 1,003 test rows. [Pinned release](https://huggingface.co/datasets/nguyenlab/vimqa/commit/90a62d96d6577fab170198fd2706f31a50524cac) · [Validation manifest](../analysis/vimqa/vimqa_validation_manifest.json) · [Test manifest](../analysis/vimqa/vimqa_test_manifest.json)

## 2. Methods

### 2.1 Matched context conditions

| Condition | Context supplied to the reader |
| --- | --- |
| Raw | All ten candidate paragraph bodies in release order. |
| IterCOMP + stop | Selected sentences accumulated across passes and rendered in source order. |
| Oracle | Complete bodies of the one or two annotated supporting paragraphs, in release order. |

Paragraph titles were excluded from rendering. Release sentences were joined with one space for input preparation. The compressor segmented each paragraph body with the spaCy sentencizer configured for English. BGE-M3 scored segments with a 0.6 dense and 0.4 sparse weighting. Each pass retained scores at or above the 90th percentile using linear interpolation. The controller could declare the evidence sufficient or emit a follow-up query. A pass that added no new evidence stopped before another controller call. The cap was five passes and controller retries were disabled. Oracle used isolated annotations. Raw and IterCOMP received the same input-only candidate file. [Transfer configuration](../configs/itercomp_vimqa.yaml) · [Base configuration](../configs/itercomp_llama_mistral.yaml) · [Compression pipeline](../src/itercomp/pipeline.py)

| Role | Checkpoint | Pinned revision |
| --- | --- | --- |
| Encoder | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` |
| Controller | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` |
| Reader | `meta-llama/Meta-Llama-3-8B-Instruct` | `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` |

The controller and reader used greedy decoding, seed 42, and 4-bit NF4 with FP16 compute and SDPA. The reader generation cap was 64 tokens, and the original prompt requested the exact sentinel `INSUFFICIENT_INFORMATION` when evidence was insufficient. The validation review locked these settings for the held-out comparison. [Reader prompt](../src/itercomp/prompts/reader.txt) · [Pilot lock](../analysis/vimqa/vimqa_pilot_lock_transfer_v1.json)

### 2.2 Metrics and inference

The primary endpoint was macro token F1 under NFC normalization, Unicode casefolding, punctuation removal, and whitespace tokenization. Vietnamese diacritics were preserved. Exact match (EM) measured equality of the normalized answer strings. A secondary scoring pass mapped predeclared whole-answer equivalents to `đúng` or `không` for references with those canonical labels. Both scoring schemes are shown. Abstention diagnostics separated exact sentinel responses from recognized refusal phrases and formatting variants. [Evaluator](../scripts/evaluate_vi.py) · [Metric implementation](../src/vi_benchmark/metrics.py)

Evidence recovery was measured at paragraph and sentence level. A release sentence counted as retained when the union of selected spaCy segment spans covered all of its non-whitespace characters. Macro recall and precision average the per-question values. Complete coverage means that all annotated evidence at the indicated granularity was retained. Pooled context retention divides the sum of supplied context tokens by the corresponding Raw sum, using the pinned Llama-3 tokenizer. Total LLM tokens sum actual controller and reader input and output tokens. Stage latency is reported separately from elapsed two-GPU runtime. [Input adapter](../src/vi_benchmark/data.py) · [Metric implementation](../src/vi_benchmark/metrics.py)

Question-paired differences used 10,000 percentile bootstrap resamples with seed 42. A sensitivity analysis resampled the 844 distinct exact gold-title sets. EM used two-sided exact McNemar tests. The prespecified success criterion combined a paired lower confidence bound above −2.00 F1 points with pooled context retention at or below 50%. Subgroup estimates and trace analyses are descriptive. Differences use unrounded values. [Experiment protocol](vietnamese_benchmarks.md) · [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json)

## 3. Validation and track selection

The dry run produced 28.26% raw F1 for both Raw and IterCOMP and 38.89% for Oracle. The three pilot configurations then used the same 60 IDs. The Vietnamese-prompt condition kept Mistral and Llama and added language instructions to both prompts. The Qwen condition used Qwen3-4B-Instruct-2507 for both controller and reader with the Vietnamese prompts. [Dry-run results](../analysis/vimqa/pilot/vimqa_val_dryrun10_transfer_report.json) · [Original-prompt pilot](../analysis/vimqa/pilot/vimqa_val_pilot60_transfer_report.json) · [Vietnamese-prompt pilot](../analysis/vimqa/pilot/vimqa_val_pilot60_vi_prompt_report.json) · [Qwen pilot](../analysis/vimqa/pilot/vimqa_val_pilot60_qwen3_4b_vi_prompt_report.json)

| Pilot configuration | Raw / IterCOMP / Oracle raw F1 (%) | IterCOMP − Raw F1 points [paired 95% CI] | IterCOMP sentence recall | Pooled retention | Total LLM tokens vs Raw | English follow-ups |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Mistral + Llama, original prompts | 22.91 / 24.36 / 38.61 | +1.45 [−5.96, +8.98] | 84.83% | 15.84% | 0.931× | 50/63 (79.37%) |
| Mistral + Llama, Vietnamese prompts | 24.54 / 29.14 / 39.13 | +4.61 [−2.28, +12.05] | 83.17% | 15.75% | 1.013× | 51/71 (71.83%) |
| Qwen3-4B, Vietnamese prompts | 24.19 / 22.08 / 35.19 | −2.11 [−11.59, +6.99] | 78.17% | 13.11% | 0.476× | 0/27 (0.00%) |

The review retained the original-prompt configuration for the primary transfer comparison with MuSiQue-Ans. English follow-ups were an explicit pilot failure. The revised Mistral prompt still produced English follow-ups frequently and raised the controller format-warning rate from 6.38% to 13.13%. Qwen reduced token use and produced Vietnamese follow-ups in this sample, while showing lower evidence recall, an immediate pass-two stall rate of 66.67%, and reader cap hits on 5.00% of IterCOMP outputs and 6.67% of Raw outputs. The pilot F1 intervals were wide. The lock preserved comparability with the English reference and recorded these trade-offs. The adapted Vietnamese-prompt configuration was tested on validation only, while `qwen-ablation-vi-prompt` was also evaluated on all 1,003 held-out test questions as a diagnostic backbone ablation (Section 4.6). [Pilot lock](../analysis/vimqa/vimqa_pilot_lock_transfer_v1.json) · [Qwen diagnostic lock](../analysis/vimqa/vimqa_pilot_lock_qwen3_4b_vi_prompt_v1.json)

## 4. Held-out results

### 4.1 Answer quality

All 1,003 questions were included in every arm. The runner recorded zero execution errors in the scored runs.

| Condition | Raw F1 | Raw EM | Boolean-mapped F1 | Boolean-mapped EM |
| --- | ---: | ---: | ---: | ---: |
| Raw | 33.83% | 18.84% (189/1,003) | 38.01% | 23.03% (231/1,003) |
| IterCOMP + stop | **36.14%** | **21.34% (214/1,003)** | **48.00%** | **33.20% (333/1,003)** |
| Oracle | 46.94% | 30.71% (308/1,003) | 63.20% | 46.96% (471/1,003) |

| Paired contrast | Endpoint | Difference (points) | Question-paired 95% CI | Gold-title cluster 95% CI |
| --- | --- | ---: | ---: | ---: |
| IterCOMP − Raw | Raw F1 | +2.31 | [+0.16, +4.42] | [+0.13, +4.43] |
| IterCOMP − Raw | Raw EM | +2.49 | [+0.40, +4.59] | [+0.40, +4.56] |
| IterCOMP − Raw | Boolean-mapped F1 | +9.99 | [+7.20, +12.79] | [+7.23, +12.85] |
| IterCOMP − Raw | Boolean-mapped EM | +10.17 | [+7.38, +12.96] | [+7.43, +12.94] |
| Oracle − IterCOMP | Raw F1 | +10.81 | [+8.67, +12.98] | [+8.57, +13.08] |
| Oracle − IterCOMP | Raw EM | +9.37 | [+7.08, +11.67] | [+7.05, +11.71] |
| Oracle − IterCOMP | Boolean-mapped F1 | +15.19 | [+12.58, +17.81] | [+12.35, +18.05] |
| Oracle − IterCOMP | Boolean-mapped EM | +13.76 | [+11.07, +16.45] | [+10.82, +16.67] |

IterCOMP met the prespecified joint F1 and retention criterion. The raw EM comparison had 70 wins and 45 losses for IterCOMP versus Raw (exact McNemar `p = 0.0248`). Under Boolean mapping, the corresponding counts were 158 and 56 (`p = 1.91 × 10⁻¹²`). Oracle improved raw EM on 121 questions and lost it on 27 relative to IterCOMP (`p = 2.08 × 10⁻¹⁵`). IterCOMP recovered 76.98% of Oracle's raw F1. The 10.81-point gap measures the advantage of supplying full gold paragraphs to the same reader under this setup. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json)

### 4.2 Subgroups and Boolean answer format

| Stratum | n | Raw F1 | IterCOMP F1 | Oracle F1 | IterCOMP − Raw points [paired 95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Other answers | 701 | 48.40% | 51.70% | 67.17% | +3.31 [+0.28, +6.36] |
| Canonical Boolean answers | 302 | 0.00% | 0.00% | 0.00% | 0.00 [0.00, 0.00] |
| One labeled paragraph | 385 | 59.30% | 58.35% | 67.08% | −0.95 [−4.29, +2.34] |
| Two labeled paragraphs | 618 | 17.96% | 22.30% | 34.40% | +4.34 [+1.64, +7.16] |
| Short context (≤4,677 characters) | 509 | 42.94% | 44.53% | 52.68% | +1.59 [−1.18, +4.44] |
| Long context (>4,677 characters) | 494 | 24.43% | 27.49% | 41.04% | +3.06 [−0.16, +6.27] |

The Boolean references showed a strong answer-format effect. Across all three arms, none of the 302 rows produced an answer that normalized to either canonical label. The literal English outputs `yes` and `no` appeared on 42 Raw, 121 IterCOMP, and 136 Oracle Boolean rows. Under the predeclared mapping, Boolean F1 was **13.91%**, **39.40%**, and **53.97%**, respectively. The mapped Boolean gain was **+25.50 points** (paired 95% CI **[+19.54, +31.46]**). The primary overall F1 gain came from the 701 non-Boolean rows. Labeled paragraph count is an evidence measure. These overlapping strata provide descriptive comparisons of the observed questions. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json) · [Per-question scores](../analysis/vimqa/test/vimqa_test1003_transfer_per_question.jsonl)

### 4.3 Evidence recovery and controller behavior

| Evidence metric | Raw | IterCOMP + stop | Oracle |
| --- | ---: | ---: | ---: |
| Macro paragraph recall | 100.00% | 94.62% | 100.00% |
| Questions with all annotated paragraphs | 100.00% | 90.53% | 100.00% |
| Macro sentence precision | 5.00% | 31.70% | 39.18% |
| Macro sentence recall | 100.00% | 84.96% | 100.00% |
| Questions with all annotated sentences | 100.00% | 75.87% | 100.00% |

IterCOMP sentence recall increased from **80.77%** on the first pass to **84.96%** at termination. In fixed-query offline replay, dense-only recall was 84.23% and hybrid recall was 84.96%. This replay estimates the scoring difference along recorded queries. A live dense-only system could generate a different sequence of follow-ups. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json) · [Replay implementation](../src/vi_benchmark/metrics.py)

The controller stopped as answerable for **608/1,003** questions (60.62%), as no progress for **383** (38.19%), and at the iteration cap for **12** (1.20%). It averaged **1.59 calls per question**, 68.18% below the hypothetical five-call cap. The cap comparison includes early answerable stops. Among no-progress stops, 288 already contained all annotated sentences and 95 still lacked evidence. Of 468 questions that attempted pass two, 82 (17.52%) stalled immediately. On 133 questions (13.26% of test), the controller judged the first pass answerable while at least one annotated sentence was missing. An incomplete annotation set is a diagnostic flag for this event. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json)

There were zero encoder truncations and zero controller parse errors. Format warnings occurred on 105 of 1,596 controller calls (6.58%). The evaluator's language heuristic flagged **799/988 follow-ups as English** (80.87%), with 176 classified as Vietnamese and 13 undetermined. This high rate persisted from validation. The heuristic uses diacritics and lexical markers, and these counts are automatic trace diagnostics. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json) · [Language heuristic](../src/vi_benchmark/metrics.py)

### 4.4 Reader abstention and failure modes

| Reader outcome | Raw | IterCOMP + stop | Oracle |
| --- | ---: | ---: | ---: |
| Exact abstention sentinel | 289 | 175 | 95 |
| Recognized refusal phrase | 0 | 1 | 1 |
| Total abstentions | 289 (28.81%) | 176 (17.55%) | 96 (9.57%) |
| Output cap hits | 3 (0.30%) | 2 (0.20%) | 1 (0.10%) |

The absolute abstention reduction was **11.27 points** relative to Raw. In a post hoc paired breakdown, 175 questions moved from Raw abstention to an IterCOMP answer, and 62 moved in the opposite direction. Another 652 had answers from both arms and 114 had abstentions from both. The first transition group contributed +3.43 points to the overall F1 difference across all 1,003 questions. The reverse group contributed −2.12 points, and the group with answers in both arms contributed +1.00 point. The breakdown is descriptive because the groups are defined by outputs observed after inference. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json) · [Per-question scores](../analysis/vimqa/test/vimqa_test1003_transfer_per_question.jsonl)

The evaluator assigned 669 IterCOMP rows to mutually exclusive diagnostic categories. A lexical answer mismatch or abstention can trigger a category. Each label is an automated flag for review.

| IterCOMP diagnostic category | Questions | Share of 669 flagged rows |
| --- | ---: | ---: |
| Reader error candidate with complete annotated evidence | 370 | 55.31% |
| Compression missed annotated evidence with an English follow-up | 75 | 11.21% |
| Compression missed annotated evidence in other cases | 124 | 18.54% |
| Reader abstained with complete annotated evidence | 100 | 14.95% |
| Infrastructure or controller failure | 0 | 0.00% |

The 96 Oracle abstentions show that access to annotated gold paragraphs leaves a reader-side bottleneck. The 199 flagged compression-loss rows identify another source of residual error. English follow-ups co-occurred with 75 of those rows. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json)

### 4.5 Compute and elapsed time

| Condition | Mean context tokens | Pooled context retained | Controller tokens / question | Reader tokens / question | Total LLM tokens / question | Reader s / question | Compression + reader s / question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 1,378.62 | 100.00% | 0.00 | 1,450.11 | 1,450.11 | 2.01 | 2.01 |
| IterCOMP + stop | 221.97 | 16.10% | 1,167.10 | 292.51 | 1,459.62 | 0.85 | 6.08 |
| Oracle | 266.47 | 19.33% | 0.00 | 336.71 | 336.71 | 0.86 | 0.86 |

IterCOMP removed **83.90%** of pooled context tokens (222,637 retained out of 1,382,754) and cut reader token use by 79.83%. Its end-to-end LLM token ratio was **1.007×** Raw, about 0.66% higher. Reader time fell by about 58%, while the combined stages took **3.02×** Raw's per-question time. Mean compression time was 5.23 seconds per question. Token totals measure LLM input and output. The measured runtime also reflects encoding, controller inference, hardware, and run orchestration. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json)

The archived run used two Tesla T4 GPUs with shards of 502 and 501 questions. The elapsed span from the first compression session to the last reader session was **1 h 20 min 57 s** for **3,009 arm-question executions**. Per-arm spans were approximately **18 min 13 s** for Raw, **54 min 24 s** for IterCOMP, and **8 min 16 s** for Oracle. The span includes the recorded model initialization and gaps between these sessions. It ends before the final merge and evaluation. [Raw shard metadata](../data/raw/vi/vimqa/runs/transfer/v1/test/raw/shard-0/compress/run_metadata.json) · [IterCOMP shard metadata](../data/raw/vi/vimqa/runs/transfer/v1/test/baseline/shard-1/read/run_metadata.json) · [Oracle shard metadata](../data/raw/vi/vimqa/runs/transfer/v1/test/oracle/shard-0/read/run_metadata.json)

### 4.6 Diagnostic held-out Qwen3-4B backbone ablation

To test whether a smaller multilingual backbone eliminates controller English drift and token overhead at test scale, the `qwen-ablation-vi-prompt` configuration (`Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`, NF4/FP16, Vietnamese language-lock prompts, cap 64) was evaluated on the exact same 1,003 held-out test questions under a separate diagnostic pilot lock. Context retention used the same pinned Llama-3 reference tokenizer, and all three arms completed with zero execution errors, zero controller parse errors, zero format warnings, and zero encoder truncations. [Qwen diagnostic lock](../analysis/vimqa/vimqa_pilot_lock_qwen3_4b_vi_prompt_v1.json) · [Qwen held-out report](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_prompt_report.json) · [Qwen config](../configs/itercomp_vi_qwen_ablation_vi_prompt.yaml)

| Measure | Qwen3-4B + Vietnamese prompts | Track 1 (Mistral-7B + Llama-3-8B) |
| --- | ---: | ---: |
| Raw / IterCOMP / Oracle raw F1 (%) | 32.29 / **32.07** / 42.99 | 33.83 / **36.14** / 46.94 |
| IterCOMP − Raw raw F1 [paired 95% CI] | **−0.23 [−2.38, +1.92]** (`inconclusive`) | **+2.31 [+0.16, +4.42]** (`meets_threshold`) |
| Raw → IterCOMP raw EM (%) | 12.46 → **14.36** (+1.89, McNemar `p = 0.110`) | 18.84 → **21.34** (+2.49, `p = 0.025`) |
| Raw / IterCOMP / Oracle Boolean-mapped F1 (%) | 35.58 / **39.54** / 52.66 | 38.01 / **48.00** / 63.20 |
| IterCOMP − Raw Boolean-mapped F1 [paired 95% CI] | **+3.96 [+1.33, +6.55]** | **+9.99 [+7.20, +12.79]** |
| IterCOMP − Raw Boolean-mapped EM (McNemar) | **+6.08** (122 wins / 61 losses, `p = 7.66 × 10⁻⁶`) | **+10.17** (158 / 56, `p = 1.91 × 10⁻¹²`) |
| Pooled context retained (Llama tokenizer) | **13.98%** (192.68 vs 1,378.62 tokens) | 16.10% (221.97 vs 1,378.62 tokens) |
| Total LLM tokens vs Raw | **0.532×** (841.07 vs 1,579.86 tokens/question) | 1.007× (1,459.62 vs 1,450.11 tokens/question) |
| Combined stage time / question (Raw → IterCOMP) | 2.78 s → **4.77 s** (reader 2.78 → 1.71 s) | 2.01 s → 6.08 s (reader 2.01 → 0.85 s) |
| English follow-ups / format warnings | **0/548 (0.00%)** / **0.00%** | 799/988 (80.87%) / 6.58% |
| Mean controller calls / pass-two immediate stalls | 1.21 / **52.12%** (197/378) | 1.59 / 17.52% (82/468) |
| Sentence recall (pass 1 → final) / all gold sentences | 80.77% → **82.83%** / 72.48% | 80.77% → **84.96%** / 75.87% |
| Reader abstentions (Raw → IterCOMP → Oracle) | 8.37% → **12.76%** → 3.69% | 28.81% → **17.55%** → 9.57% |
| Reader output cap hits (Raw / IterCOMP / Oracle) | 6.08% / 3.29% / 2.19% | 0.30% / 0.20% / 0.10% |

Qwen3-4B eliminated controller English drift (**0/548** follow-ups flagged as English) and format warnings (**0/1,218** calls) while cutting end-to-end LLM token usage by **46.8%** (**0.532×** Raw at **13.98%** pooled context retention). However, its raw F1 contrast was **−0.23 points** (paired 95% CI **[−2.38, +1.92]**, gold-title cluster 95% CI **[−2.48, +2.00]**), crossing the −2.00 margin (`inconclusive`). Three patterns from the per-question traces explain the divergence from Track 1: (1) Qwen3-4B abstained far less on Raw (**8.37%**) than Llama-3 (**28.81%**), so compression increased abstention to **12.76%** (83 Raw-answered questions became IterCOMP abstentions, contributing −3.76 F1 points, versus 39 reverse transitions contributing +2.20 points); (2) Qwen3-4B stalled more frequently on pass two (**52.12%** vs 17.52%), limiting follow-up sentence recall recovery to **82.83%** (+2.76 raw F1 points on one-paragraph questions, n = 385, vs −2.09 points on two-paragraph questions, n = 618); and (3) Qwen3-4B generated longer answers (mean 21.74 Raw and 17.56 IterCOMP output tokens, with 14.24% Raw cap hits on Boolean questions), depressing lexical overlap while allowing compression to improve Boolean-mapped F1 by **+3.96 points** (**+14.33 points** on the 302 Boolean questions). [Qwen held-out report](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_prompt_report.json) · [Qwen per-question scores](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_prompt_per_question.jsonl)

## 5. Comparison with the MuSiQue-Ans reference

The prior English reference used the original abstention prompt on 2,417 MuSiQue-Ans development questions. The table uses within-benchmark contrasts and ratios. The benchmarks differ in language, answer formats, pool sizes, evidence annotation, and evaluation splits. The English figures come from the locked project reference and stall-stop replay. [MuSiQue paper](https://aclanthology.org/2022.tacl-1.31/) · [Project reference values](../scripts/evaluate_vi.py#L417) · [Stall-stop replay](../analysis/stall_stop_replay_dev.json)

| Measure | VIMQA test | MuSiQue-Ans development |
| --- | ---: | ---: |
| IterCOMP − Raw F1 | +2.31 points [95% CI +0.16, +4.42] | +11.17 points |
| Pooled context retained | 16.10% | 18.50% |
| IterCOMP F1 / Oracle F1 | 76.98% | 45.34% |
| Oracle − IterCOMP F1 | 10.81 points | 21.46 points |
| IterCOMP / Raw total LLM tokens | 1.007× | 0.947× |
| Raw → IterCOMP abstention | 28.81% → 17.55% | 84.44% → 60.78% |
| No-progress stops | 38.19% | 73.52% |
| Mean controller iterations | 1.59 | 2.46 |

Both runs showed lower abstention and substantial context reduction after compression. VIMQA showed a smaller F1 gain and used about 0.66% more total LLM tokens than its Raw arm. VIMQA had fewer stall stops and more frequent early answerability judgments. The differences could reflect the candidate pool, reader behavior, or evidence demands as well as language. The two-labeled-paragraph VIMQA stratum describes annotation structure, while the MuSiQue strata use explicit reasoning hops. [Held-out evaluator report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json) · [Stall-stop replay](../analysis/stall_stop_replay_dev.json)

## 6. Limitations and conclusion

The held-out primary evidence covers one fixed-pool Vietnamese dataset, one original-prompt model stack, and a deterministic decoding configuration, supplemented by a diagnostic held-out Qwen3-4B ablation (Section 4.6). The English spaCy segmentation and answer normalization can affect how evidence and answers are counted. Token F1 rewards lexical overlap and remains sensitive to paraphrases. Gold-span coverage measures agreement with the dataset annotations. Text outside the annotated spans can also supply sufficient evidence. Cluster resampling addresses shared exact gold-title sets, while different sets may still share articles. Language flags, evidence-loss categories, and abstention transitions were derived from automated traces. The Vietnamese-prompt Mistral + Llama configuration was evaluated on the 60-question validation pilot only. Primary held-out transfer claims apply to the locked original-prompt configuration.

On VIMQA, IterCOMP + stop met the prespecified quality-and-retention criterion with a **+2.31-point** raw F1 improvement at **16.10%** context retention. The result was similar under question-paired and gold-title-cluster resampling. Fewer reader abstentions accompanied the gain, and Oracle retained a **10.81-point** raw F1 lead. The reduction in the reader's workload translated into faster reading, while controller and encoder work kept total LLM tokens near parity and made the full pipeline slower than Raw. These findings support compact reader context as the primary benefit in this run, with controller overhead and stronger evidence selection as the main unresolved trade-offs.

## Reproducibility and references

The held-out report and per-question results for both Track 1 (`transfer`) and the diagnostic Qwen3-4B ablation (`qwen-ablation-vi-prompt`) were regenerated from their three merged prediction files. All regenerated files matched the saved evaluator outputs byte for byte. The evaluator checked question IDs, arm identities, artifact SHA-256 values, the validation lock, and the official test manifest. The Kaggle run metadata recorded Python 3.13.16, PyTorch 2.11.0 with CUDA 13.0, Transformers 4.51.3, FlagEmbedding 1.3.5, spaCy 3.8.16, and bitsandbytes 0.49.2. [Test manifest](../analysis/vimqa/vimqa_test_manifest.json) · [Track 1 test report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json) · [Track 1 per-question results](../analysis/vimqa/test/vimqa_test1003_transfer_per_question.jsonl) · [Qwen test report](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_prompt_report.json) · [Qwen per-question results](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_prompt_per_question.jsonl) · [Kaggle notebook](../notebooks/run_vi_benchmarks_kaggle.ipynb)

- Nguyen-Khang Le, Dieu-Hien Nguyen, Tung Le, and Minh Nguyen. 2022. *VIMQA: A Vietnamese Dataset for Advanced Reasoning and Explainable Multi-hop Question Answering*. LREC, 6521–6529. [ACL Anthology](https://aclanthology.org/2022.lrec-1.700/)
- JungMin Yun and YoungBin Kim. 2026. *IterCOMP: Reasoning-aware Adaptive Prompt Compression for Multi-hop Question Answering*. ACL, 33827–33840. [ACL Anthology](https://aclanthology.org/2026.acl-long.1559/)
- Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. 2022. *MuSiQue: Multihop Questions via Single-hop Question Composition*. Transactions of the Association for Computational Linguistics, 10, 539–554. [ACL Anthology](https://aclanthology.org/2022.tacl-1.31/)
- Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, and Aubrey M. Brueckner. 2026. *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. Used for the report's source verification and drafting workflow. [arXiv](https://arxiv.org/abs/2609.00065)
