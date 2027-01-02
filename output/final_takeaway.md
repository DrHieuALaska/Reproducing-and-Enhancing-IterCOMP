# IterCOMP final takeaway

**Current baseline: `stop_titled_revised_non_compact_reader`.** Compared with our original IterCOMP reproduction, answer F1 rose from **13.96 to 25.74** on calibration and from **17.80 to 24.66** on the held-out evaluation set. Early stopping reduced compression work, paragraph titles improved evidence coverage on calibration, and the cited reader improved answer scores on identical saved evidence. The final system uses fewer LLM tokens overall than the original reproduction, but takes longer per question because it generates an evidence trace before answering.

## Architecture changes

| Component | Original reproduction | Current baseline |
|---|---|---|
| Evidence selection | BGE-M3 scores sentence bodies. Dense and sparse scores are mixed 60/40. The controller's query retrieves at or above the per-pass 90th percentile, and the system accumulates unique sentence IDs in source order. | BGE-M3 scores `title: sentence`. The controller and the reader also see titles beside retained sentences. The scoring weights, P90, sentence boundaries, source offsets, and accumulation order are preserved. |
| Controller and stopping | Mistral checks sufficiency and, if needed, generates one follow-up for retrieval against the original sentence pool. Compression ends on an answerable decision or at the five-pass cap, counting the initial pass. | `stop` also ends compression when a follow-up retrieval adds zero new sentence IDs. It skips the redundant controller call on that pass. |
| Reader and abstention | One Llama call returns a concise answer or `INSUFFICIENT_INFORMATION`. The local output cap is 64 tokens. | One Llama call writes short facts cited by retained sentence ID, checks how those facts connect, then emits a concise `ANSWER:` field. If a required relation is unsupported, the prompt asks for a `MISSING:` field and an explicit abstention. |
| Reader output handling | The response is scored as the answer after extracting the abstention sentinel. | The parser scores the answer field separately, reads grouped citation IDs, skips headings, flags IDs outside the retained evidence, and detects truncation. The revised non-compact reader raised the local cited-reader cap from 192 to 384 tokens to fit the evidence and final answer. |

The final run pins BGE-M3 at `5617a9f61b028005a4858fdac845db406aefb181`, Mistral-7B-Instruct-v0.3 at `c170c708c41dac9275d15a8fff4eca08d52bab71`, and Meta-Llama-3-8B-Instruct at `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`. Cited facts are an inference-time design inspired by *Making Long-Context Language Models Better Multi-Hop Reasoners*, which studied evidence attribution in a multitask, data-augmented training setup. Gold answers and verified evidence labels are used after inference for scoring. [Original config](../configs/itercomp_original.yaml) · [Final config](../configs/itercomp_stall_stop_with_titles_revised_cited_reader.yaml) · [Reader prompt](../src/itercomp/prompts/reader_cited_facts.txt) · [Reader paper](https://aclanthology.org/2024.acl-long.135/)

## Answer scores and where the gains came from

Scores are percentages from the repository scorer. Calibration uses 150 training examples, balanced across two, three, and four hops. Held-out evaluation uses the 2,417-question MuSiQue-Ans development split. The no-title `stop` evaluation scores come from an offline replay of saved traces.

| Local run | Calibration EM | Calibration F1 | Evaluation EM | Evaluation F1 |
|---|---:|---:|---:|---:|
| Original IterCOMP reproduction | 10.00 | 13.96 | 12.78 | 17.80 |
| + `stop` | 10.00 | 13.96 | 12.78 (replay) | 17.80 (replay) |
| + paragraph titles, original reader | 14.00 | 18.96 | 14.81 | 20.22 |
| + revised non-compact cited reader **(current)** | **18.67** | **25.74** | **16.67** | **24.66** |
| **Current minus original, points** | **+8.67** | **+11.78** | **+3.89** | **+6.85** |

- **Early stopping saved work.** On calibration, `stop` preserved the selected evidence and answers for all 150 questions while reducing mean passes from **4.47 to 2.62**. A separate offline replay of the original evaluation traces preserved the EM and F1 of all 2,417 questions and reduced mean passes from **4.24 to 2.46**. [Evaluation replay](../analysis/stall_stop_replay_dev.json)
- **Titles improved evidence selection.** The paired calibration change earned **+4.00 EM and +5.00 F1 points**, with paragraph support F1 rising from **39.20 to 46.88**. Title-aware sentence scoring and title access in the prompts were introduced together. [Title comparison](stop_with_titles_baseline_analysis.md)
- **The reader alone improved answers.** On identical titled contexts, it earned **+4.00 EM and +6.12 F1 points** on calibration when blank answers receive zero credit in both arms. On evaluation it earned **+1.86 EM and +4.43 F1 points**, with **192 new exact answers and 147 losses**. Explicit abstentions fell from **1,398 to 888**. The final evaluation recorded **14 invalid answer lines and 5 truncation flags** after normalizing tagged `ANSWER:` fields. The answerable-only split measures false abstentions and QA accuracy here. Answerability on unanswerable questions remains unmeasured. [Saved calibration results](../analysis/final_baseline_results.json) · [Evaluation notebook](../notebooks/run_stop_titles_revised_cited_reader_full_evaluation_kaggle.ipynb)

The standard calibration scorer awarded one normalized blank match in both the original and final runs. With blank credit set to zero, the original is **9.33 EM / 13.30 F1** and the final baseline is **18.00 EM / 25.07 F1**. The overall improvement is the same in points.

## Verified sentence evidence on calibration

The title change made **224/317 verified hops** usable, up from **199/317** with no-title `stop`. Among the **52 fully verified questions**, complete retained chains increased from **13 to 21**. The reader comparison below holds these titled contexts fixed. A complete citation chain indicates overlap with a verified evidence set. Each claim's entailment still requires checking against the cited text. [Sentence-label audit](../docs/calibration_sentence_labels_title_audit.md) · [Labels](../data/benchmark/calibration/sentence_labels_v3.jsonl)

| Group on titled contexts | Original reader exact / F1 | Revised reader exact / F1 |
|---|---:|---:|
| 52 questions with every hop verified | 9/52 · 27.19 | 13/52 · 34.30 |
| 21 of those with every evidence hop retained | 7/21 · 43.65 | 10/21 · 58.73 |

On the 21 complete-evidence questions, the revised reader recovered **3 exact answers**, preserved all **7** prior exact answers, and reduced explicit abstentions from **7 to 0**. It cited a complete verified chain on **15/21** questions. The **11 remaining misses** show how often the reader can still fail even when all required sentences are present. On that group, the shortest-answer-span prompt recovered **0** exact answers and preserved all **10** correct answers. The evidence-to-answer verifier recovered **0**, lost **1** of the 10, and added **1,012 tokens and 16.92 seconds** per question on average. The held-out evaluation has paragraph-level evidence labels. [Answer-span notebook](https://github.com/DrHieuALaska/Reproducing-and-Enhancing-IterCOMP/blob/76c1316d9ad9c01a5c6eb78b2d347fc441026849/notebooks/run_stop_titles_answer_span_reader_calibration_kaggle.ipynb) · [Verifier notebook](https://github.com/DrHieuALaska/Reproducing-and-Enhancing-IterCOMP/blob/76c1316d9ad9c01a5c6eb78b2d347fc441026849/notebooks/run_stop_titles_evidence_to_answer_verifier_calibration_kaggle.ipynb)

## Compression and cost

Split-level means are per question. Token-weighted retention divides total compressed-context tokens by total raw-context tokens. Context tokens count the evidence text. LLM tokens count all controller and reader input and output. Timings are recorded stage times from the saved runs.

| Measure | Calibration original | Calibration current | Evaluation original | Evaluation current |
|---|---:|---:|---:|---:|
| Paragraph support F1 (%) | 39.20 | 46.88 | 39.22 | 47.04 |
| Questions retaining every gold paragraph (%) | 39.33 | 44.67 | 51.68 | 51.97 |
| Raw-context tokens | 2,223 | 2,331 | 2,267 | 2,376 |
| Compressed-context tokens | 439 | 508 | 419 | 490 |
| Token-weighted retention (%) | 19.77 | 21.79 | 18.49 | 20.61 |
| Compression passes | 4.47 | 2.26 | 4.24 | 2.34 |
| Total LLM tokens | 3,743 | 2,708 | 3,524 | 2,698 |
| Compression time (s) | 15.60 | 7.97 | 14.21 | 8.24 |
| Reader time (s) | 1.01 | 11.45 | 0.93 | 10.96 |
| Total time (s) | 16.61 | 19.42 | 15.15 | 19.20 |

The final reader and original reader on the titled evaluation contexts both received the same **490 tokens of evidence** on average. The revised prompt and response increased reader usage from **558 input + 5 output** to **705 input + 149 output** tokens. Compared with the original reproduction, the final pipeline used about **23% fewer total LLM tokens** on evaluation while taking about **4.05 seconds longer** per question.

The published IterCOMP dev result is **16.67 EM / 27.36 F1**, with a reported compressed-to-raw ratio of **0.14**. Our final local result matches that reference in EM and is **2.70 F1 points below** it, retaining **20.61%** by our token-weighted calculation. The local checkpoint choices, tokenization, and ratio aggregation limit direct comparison with the paper. The experiment establishes an improvement over our own reproduction. [Paper comparison notes](../analysis/paper_reproduction_comparison.json) · [IterCOMP paper](https://aclanthology.org/2026.acl-long.1559.pdf)

## Run records

- Original reproduction: `itercomp_runs_export_calibration.zip` and `itercomp_runs_export_evaluation.zip`.
- Title comparison: `calibration_stop_titles_fa92b351784c.zip` and `evaluation_stop_with_titles_24843d9441f7.zip`.
- Current baseline: `calibration_stop_titles_revised_cited_reader.zip` and `evaluation_stop_titles_revised_cited_reader.zip`.
- Follow-up reader experiments: `calibration_stop_titles_answer_span_reader.zip` and `calibartion_verifier_evidence_audit.zip`.
