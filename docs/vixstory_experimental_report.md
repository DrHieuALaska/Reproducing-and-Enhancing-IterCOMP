# Stall-Aware IterCOMP on VixSTORY

*Experimental report for review · 10 December 2026*

## Abstract

This study evaluated stall-aware IterCOMP for Vietnamese university admissions question answering under fixed-pool retrieval. All 1,700 official VixSTORY test questions were evaluated in four conditions using the same Llama-3 reader. Raw received ten BM25 passages, IterCOMP + stop received selected sentences from the same pool, Retrieved Gold received its annotated passages, and Full Gold Oracle received all annotated passages from the corpus. IterCOMP raised macro answer F1 from **1.47% to 11.00%**, a paired improvement of **9.53 points** (95% CI **[8.58, 10.50]**), while retaining **32.94%** of pooled context tokens. It met the prespecified quality-and-retention criterion. Retrieved Gold reached **14.13%** and Full Gold Oracle reached **19.91%**. BM25 had complete evidence for **15.88%** of test questions and retrieved zero annotated passages for **37.29%**. IterCOMP reduced mean reader-stage time from 4.72 to 3.31 seconds per question. The combined compression and reading stages took 13.71 seconds, with **1.394×** the recorded LLM tokens of Raw. The experiment shows a gain in lexical answer quality and a smaller reader context, with substantial remaining retrieval and answer-quality gaps. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json)

## 1. Objective and study design

VixSTORY is a Vietnamese question-answering benchmark built from admissions regulations and related materials across six universities. Its annotated reasoning spans one to five hops and includes both within-institution and cross-institution questions. This experiment tested whether compressing a retrieved context could improve answer quality with a fixed candidate pool. Access to annotated evidence depended on retrieval from a 3,462-passage corpus. The evaluation distinguishes retrieval coverage from evidence retained by compression. [VixSTORY paper](https://link.springer.com/chapter/10.1007/978-981-92-2014-4_19) · [Dataset card](https://huggingface.co/datasets/ura-hcmut/VixSTORY) · [Experiment protocol](vietnamese_benchmarks.md)

Retriever screening used all 246 validation questions. The four generation pilots used the same 60 validation IDs. The held-out experiment included all 1,700 test questions, of which 976 were cross-institution and 724 within-institution. Two disjoint test tranches of 850 questions were merged into the full result. The corpus join reproduced the inline gold passage text, title, institution, and order for all 246 validation and all 1,700 test questions. Every held-out question had a record in each of the four conditions. [Validation manifest](../analysis/vixstory/vixstory_validation_manifest.json) · [Test manifest](../analysis/vixstory/vixstory_test_manifest.json) · [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json)

## 2. Methods

### 2.1 Retrieval and study conditions

BM25 ranked passage bodies with `k1 = 1.5` and `b = 0.75`, using accent-preserving Unicode word tokens. Retriever screening also evaluated BGE-M3 hybrid scoring with a 0.6 dense and 0.4 sparse weighting. Both retrievers indexed text without titles and broke ties by passage ID. The held-out experiment froze BM25 at ten results per question. Raw and IterCOMP drew from the same ranked pool. The two gold conditions used annotation-based passage selection as diagnostic comparisons. [Retrieval comparison](../analysis/vixstory/vixstory_retrieval_validation.json) · [Retriever implementation](../src/vi_benchmark/retrieval.py) · [Pilot lock](../analysis/vixstory/vixstory_pilot_lock_transfer_v2_headers.json)

| Condition | Evidence supplied to the reader |
| --- | --- |
| Raw | The full bodies of the ten BM25 passages. |
| IterCOMP + stop | Sentences selected and accumulated from the same ten passages. |
| Retrieved Gold | Full bodies of only the annotated passages present in the BM25 pool. If none were retrieved, the reader received an empty context. |
| Full Gold Oracle | Full bodies of all annotated passages, resolved from the corpus in inline annotation order. |

The transfer configuration rendered `[Institution | Title]` headers in all four conditions. The renderer prepended a passage header to each passage body in the full-passage conditions and to each selected segment in IterCOMP. This metadata adds to the charged context. The compressor segmented bodies with the English-configured spaCy sentencizer. Its BGE-M3 segment scores combined dense and sparse relevance with weights 0.6 and 0.4. Each pass selected segments at or above the linearly interpolated 90th percentile. The controller could request a follow-up search within the frozen pool. A pass that added no new evidence ended before another controller call. The experiment used at most five passes, zero retries, and seed 42. [Input adapter](../src/vi_benchmark/data.py) · [Context renderer](../src/itercomp/prompt_builder.py) · [Compression pipeline](../src/itercomp/pipeline.py)

| Role | Checkpoint | Pinned revision |
| --- | --- | --- |
| Segment encoder | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` |
| Controller | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` |
| Reader | `meta-llama/Meta-Llama-3-8B-Instruct` | `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` |

The controller and reader used greedy decoding, 4-bit NF4 with FP16 compute, and SDPA. The reader used the original prompt with the `INSUFFICIENT_INFORMATION` sentinel and a 256-token generation cap. The Llama runtime rejected inputs whose chat-formatted prompt plus the reserved generation budget exceeded 8,192 tokens. The pilot lock recorded the chosen retriever, prompts, headers, tokenizer, and cap. [Transfer configuration](../configs/itercomp_vixstory.yaml) · [Checkpoint pins](../configs/itercomp_vimqa.yaml) · [Reader prompt](../src/itercomp/prompts/reader.txt) · [Reader budget check](../src/itercomp/backends/transformers_backend.py) · [Pilot lock](../analysis/vixstory/vixstory_pilot_lock_transfer_v2_headers.json)

### 2.2 Outcomes and statistical analysis

The primary outcome was macro token F1 with Unicode NFC, casefolding, punctuation removal, and whitespace tokenization. Vietnamese diacritics were preserved. Failed executions scored zero in the primary analysis. The evaluator averaged passage-recall ratios over questions and counted a gold passage as retained after compression when any segment from it survived. Conditional retention measures the fraction of initially retrieved gold passages that survived, averaged over questions with at least one gold passage in the pool. Pooled context retention divides the sum of presented context tokens by the Raw sum using the pinned Llama tokenizer. LLM token totals sum the recorded input and output counts for controller and reader, using their respective tokenizers. [Metric implementation](../src/vi_benchmark/metrics.py) · [Evaluator](../scripts/evaluate_vi.py)

Question-paired contrasts used 10,000 percentile bootstrap resamples with seed 42. A sensitivity analysis resampled 587 distinct annotated source-document prefixes. Each question's weight averaged its membership across source documents. The primary criterion required a paired lower confidence bound above **−2.00 F1 points** and pooled context retention at or below **50%**. Subgroups and trace diagnostics are descriptive. Differences use unrounded scores. [Experiment protocol](vietnamese_benchmarks.md) · [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json)

## 3. Validation and configuration choice

### 3.1 Retriever screening

| Retriever | K | Macro Recall@K | All gold passages in pool | Zero gold passages in pool |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 10 | 45.53% | 38.62% | 47.15% |
| BM25 | 15 | 49.59% | 42.28% | 42.68% |
| BGE-M3 hybrid | 10 | 40.79% | 34.15% | 51.63% |
| BGE-M3 hybrid | 15 | 44.72% | 37.40% | 47.15% |

BM25 had higher recall and complete coverage than hybrid at both depths. BM25 at 15 improved recall by 4.07 points relative to BM25 at 10. The pilot lock selected 10 passages to limit reader context length. Its validation screening recorded 4 of 246 contexts above 7,936 tokens for BM25 at 10 versus 32 for BM25 at 15 with headers. This was a context-length screen, and the actual runtime check also counted question and chat-template tokens. [Retriever screening](../analysis/vixstory/vixstory_retrieval_validation.json) · [Pilot lock](../analysis/vixstory/vixstory_pilot_lock_transfer_v2_headers.json)

### 3.2 Generation pilots

| Pilot configuration | Raw F1 | IterCOMP F1 | Retrieved Gold F1 | Full Gold F1 | IterCOMP − Raw points [95% CI] | Pooled retention | IterCOMP / Raw LLM tokens |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Transfer, without headers | 3.27% | 21.06% | 16.33% | 18.75% | +17.79 [10.63, 25.44] | 24.96% | 1.001× |
| Transfer, with headers | 5.91% | 18.22% | 21.01% | 23.01% | +12.32 [5.65, 19.24] | 27.22% | 1.021× |
| Vietnamese prompts, with headers | 4.91% | 19.76% | 23.76% | 26.08% | +14.85 [8.80, 21.32] | 27.60% | 1.121× |
| Qwen3-4B with Vietnamese prompts and headers | 42.21% | 40.22% | 32.30% | 45.35% | −1.99 [−6.70, 2.25] | 27.74% | 0.698× |

With headers, the original-prompt pilot ordered the arm means as Full Gold Oracle, Retrieved Gold, IterCOMP, and Raw. Without headers, IterCOMP had the highest pilot mean and the paired interval for Full Gold minus IterCOMP included zero. The lock selected headers for source attribution and this diagnostic ordering. The Vietnamese prompts increased format warnings from 42.47% to 58.02% of controller calls and raised the English-flagged follow-up rate from 14/16 (87.50%) to 25/27 (92.59%). The Qwen ablation replaced both controller and reader. All 35 follow-ups in that pilot were classified as Vietnamese, and the token ratio fell to 0.698× Raw, with an inconclusive within-configuration F1 contrast. The held-out experiment used the original prompts with headers. [Pilot without headers](../analysis/vixstory/pilot/vixstory_val_pilot60_transfer_v1_no_headers_report.json) · [Selected pilot](../analysis/vixstory/pilot/vixstory_val_pilot60_transfer_v2_headers_report.json) · [Vietnamese-prompt pilot](../analysis/vixstory/pilot/vixstory_val_pilot60_vi_prompt_v2_headers_report.json) · [Qwen pilot](../analysis/vixstory/pilot/vixstory_val_pilot60_qwen3_4b_vi_prompt_v2_headers_report.json) · [Pilot lock](../analysis/vixstory/vixstory_pilot_lock_transfer_v2_headers.json)

## 4. Held-out results

### 4.1 Answer quality and adequacy of the retrieved pool

| Condition | Macro F1 | Execution errors | Pooled context retained |
| --- | ---: | ---: | ---: |
| Raw | 1.47% | 74/1,700 (4.35%) | 100.00% |
| IterCOMP + stop | **11.00%** | 5/1,700 (0.29%) | **32.94%** |
| Retrieved Gold | 14.13% | 0/1,700 (0.00%) | 8.97% |
| Full Gold Oracle | 19.91% | 6/1,700 (0.35%) | 37.07% |

| Paired contrast | F1 difference (points) | Question-paired 95% CI | Document-cluster 95% CI |
| --- | ---: | ---: | ---: |
| IterCOMP − Raw | +9.53 | [8.58, 10.50] | [7.89, 11.30] |
| Full Gold − IterCOMP | +8.91 | [7.80, 9.99] | [8.13, 9.77] |
| Full Gold − Retrieved Gold | +5.79 | [4.78, 6.78] | [5.07, 6.54] |
| Retrieved Gold − IterCOMP | +3.13 | [2.22, 4.01] | [2.50, 3.78] |

IterCOMP met the joint criterion. Its F1 was **55.24%** of Full Gold Oracle F1. The 5.79-point Full Gold versus Retrieved Gold contrast measures the observed benefit of giving the reader all annotated passages over the annotated subset from BM25. The 3.13-point Retrieved Gold advantage over IterCOMP compares gold passage selection with compressed selection inside the same pool. The latter contrast reflects both passage choice and how much of each passage was presented to the reader. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json)

Raw's 74 errors were all reader context-limit rejections. IterCOMP had three such reader rejections and two controller JSON parse errors. Full Gold Oracle had six context-limit rejections. In a post hoc sensitivity analysis over the **1,624 questions completed by both Raw and IterCOMP**, macro F1 was **1.54% versus 11.42%**, a paired **+9.88 points** (95% CI **[8.89, 10.89]**). The gain remained visible on jointly completed questions. This sensitivity set excludes failures from either arm and therefore estimates a different target from the full-split result. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json) · [Per-question scores](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_per_question.jsonl) · [Runtime context check](../src/itercomp/backends/transformers_backend.py)

### 4.2 Results by retrieval coverage, institution scope, hops and linked passages

BM25@10 achieved **33.05% macro passage recall** on test, compared with 45.53% on the validation split. The test pool contained all annotated passages for **270** questions, part of the evidence for **796**, and zero annotated passages for **634**. After compression, macro passage recall was **27.73%**. IterCOMP retained **79.71%** of the annotated passages already present in the pool, averaged over the 1,066 questions with at least one. A total of **225/1,700 (13.24%)** kept all gold passages after compression, including **225/270 (83.33%)** of the questions with a complete pool. A retained passage could be represented by a single sentence. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json) · [Test manifest](../analysis/vixstory/vixstory_test_manifest.json)

| Stratum | n | BM25 macro recall | Raw F1 | IterCOMP F1 | Retrieved Gold F1 | Full Gold F1 | IterCOMP − Raw points [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| All gold in pool | 270 | 100.00% | 6.52% | 31.35% | 40.20% | 40.40% | +24.83 [21.48, 28.33] |
| Partial gold in pool | 796 | 36.68% | 0.62% | 8.99% | 10.40% | 15.54% | +8.37 [7.12, 9.66] |
| Zero gold in pool | 634 | 0.00% | 0.39% | 4.85% | 7.70% | 16.68% | +4.47 [3.50, 5.45] |
| Within-institution | 724 | 58.96% | 2.87% | 21.45% | 26.14% | 31.51% | +18.58 [16.78, 20.42] |
| Cross-institution | 976 | 13.84% | 0.43% | 3.24% | 5.21% | 11.30% | +2.81 [2.17, 3.51] |

BM25 retrieved all annotated evidence for 270 within-institution questions and for zero cross-institution questions. Even with Full Gold, cross-institution F1 was 11.30%, compared with 31.51% within institutions. These observations identify both sparse retrieved support and lower reader performance with all annotated evidence available as constraints on cross-institution performance. The zero-gold Retrieved Gold arm sent empty contexts. Its 7.70% lexical F1 measures overlap with reference answers under that condition. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json) · [Retrieved Gold input construction](../src/vi_benchmark/data.py)

| Annotated hops | n | BM25 macro recall | Raw F1 | IterCOMP F1 | Retrieved Gold F1 | Full Gold F1 | IterCOMP − Raw points [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 212 | 83.02% | 5.94% | 34.85% | 39.12% | 44.37% | +28.91 [25.04, 32.83] |
| 2 | 206 | 44.42% | 2.30% | 14.04% | 20.87% | 34.24% | +11.73 [8.90, 14.71] |
| 3 | 883 | 21.28% | 0.67% | 4.56% | 6.42% | 11.03% | +3.89 [3.01, 4.82] |
| 4 | 196 | 28.34% | 0.53% | 11.11% | 15.40% | 23.11% | +10.58 [8.09, 13.22] |
| 5 | 203 | 25.12% | 0.35% | 10.90% | 13.46% | 15.35% | +10.55 [8.12, 13.02] |

| Linked gold passages | n | BM25 macro recall | Raw F1 | IterCOMP F1 | Retrieved Gold F1 | Full Gold F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 212 | 83.02% | 5.94% | 34.85% | 39.12% | 44.37% |
| 2 | 206 | 44.42% | 2.30% | 14.04% | 20.87% | 34.24% |
| 3 | 191 | 35.78% | 1.41% | 14.30% | 18.63% | 26.22% |
| 4 | 193 | 28.24% | 0.54% | 11.28% | 16.13% | 23.28% |
| 5 | 898 | 19.11% | 0.44% | 3.91% | 5.29% | 8.78% |

Retrieval and answer quality were highest on single-hop questions. Three-hop results were lower than those for four or five hops, alongside lower retrieval recall. When grouping by linked gold passages, all four arms reached their lowest F1 on questions requiring five passages. The hop and passage-count rows describe overlapping aspects of question difficulty. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json)

### 4.3 Abstention, controller traces, and failure categories

| Reader outcome | Raw | IterCOMP + stop | Retrieved Gold | Full Gold Oracle |
| --- | ---: | ---: | ---: | ---: |
| Outputs recorded | 1,626 | 1,695 | 1,700 | 1,694 |
| Exact abstention sentinel | 1,531 | 1,105 | 1,003 | 862 |
| Other recognized refusal phrases | 0 | 0 | 4 | 3 |
| Total abstention among recorded outputs | 94.16% | 65.19% | 59.24% | 51.06% |
| Output cap hits among recorded outputs | 12 (0.74%) | 11 (0.65%) | 17 (1.00%) | 44 (2.60%) |

The recorded-output abstention rate fell by **28.97 points** from Raw to IterCOMP. In the 1,624 jointly completed cases, 527 questions moved from Raw abstention to an IterCOMP answer, 40 moved in the opposite direction, 55 produced answers in both arms, and 1,002 produced abstentions in both. The first transition accounted for +10.35 points of the jointly completed sample's net F1 change. These groups are defined from observed outputs after inference. Full Gold Oracle still abstained on 865 recorded outputs, indicating that access to all annotated passages frequently coincided with abstention. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json) · [Per-question scores](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_per_question.jsonl)

IterCOMP ended as answerable on **1,457** questions (85.71%), as no progress on **224** (13.18%), at its iteration cap on **14** (0.82%), and with an error on **5** (0.29%). It averaged **1.35 controller calls** per question, **72.95%** below a hypothetical five calls on every question. Of 224 no-progress stops, 220 lacked at least one annotated passage in the final context. Twenty-two of 385 attempted second passes stalled immediately (5.71%). The controller judged **1,096** first-pass contexts answerable despite incomplete annotated passage coverage. Because the initial BM25 pool often lacked passages, this diagnostic can reflect both missing retrieval and compressor omissions. Annotation completeness is an evidence proxy. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json)

Of 837 logged follow-ups, **723 (86.38%)** were flagged as English, 113 as Vietnamese and one as undetermined. Two of 2,299 controller calls failed to parse, and 968 (42.11%) raised format warnings. Zero encoder truncations were recorded. First-pass support recall was **27.32%** in the 1,698 questions with an iteration trace. On the same trace analysis set, fixed-query replay reached **26.93%** with dense-only scoring and **27.73%** with hybrid scoring. This replay keeps the observed sequence of queries fixed. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json) · [Trace and replay implementation](../src/vi_benchmark/metrics.py)

| IterCOMP diagnostic category | Questions | Share of all 1,700 |
| --- | ---: | ---: |
| Stage-1 pool missed some or all annotated passages | 1,425 | 83.82% |
| Reader error candidate with all evidence retained | 187 | 11.00% |
| Reader abstained with all evidence retained | 38 | 2.24% |
| Compression lost annotated passages, with an English follow-up | 1 | 0.06% |
| Compression lost annotated passages, other cases | 44 | 2.59% |
| Infrastructure or controller error | 5 | 0.29% |

The evaluator assigns a single category and checks retrieval before compression and reader categories. All rows received a flag because every row had subperfect lexical F1 or met another failure criterion. These are automated diagnostics. The reader error category can include valid paraphrases and partial answers as well as substantive errors. [Failure categorization implementation](../src/vi_benchmark/metrics.py) · [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json)

### 4.4 Compute and context efficiency

| Condition | Mean context tokens | Controller tokens / question | Reader tokens / question | Total LLM tokens / question | Reader s / question | Compression + reader s / question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 4,570.73 | 0.00 | 4,243.53 | 4,243.53 | 4.72 | 4.72 |
| IterCOMP + stop | 1,505.47 | 4,311.07 | 1,606.09 | 5,917.16 | 3.31 | 13.71 |
| Retrieved Gold | 410.16 | 0.00 | 527.98 | 527.98 | 2.35 | 2.35 |
| Full Gold Oracle | 1,694.48 | 0.00 | 1,799.87 | 1,799.87 | 4.83 | 4.83 |

IterCOMP removed **67.06%** of pooled context tokens and reduced mean reader-stage time by **29.87%**. Mean compression time was **10.40 seconds per question**. Recorded combined latency was **2.90×** Raw and total LLM tokens were **39.44% higher**. Raw's 74 rejected prompts recorded zero generated and input LLM tokens. On jointly completed questions, the IterCOMP/Raw ratio was **1.269×** for total tokens and **2.68×** for combined stage time. Thus the measured overhead remained on that subset. Archived timing values are per-question stage measurements. The available merged test metadata supports provenance checks, while GPU wall time for the full run is unavailable from those files. [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json) · [Per-question scores](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_per_question.jsonl)

### 4.5 Blinded audit status

The test bundle defines an 80-question blinded sample. The export contains **320 candidate answers** with 80 per arm. The key's bundle and prediction digests match the held-out report. All fields for institution attribution, numerical values and dates, multi-part completeness, and overall correctness remain unfilled. Human-rated correctness, factual grounding, and the linked paired comparison therefore remain unmeasured. The main findings use lexical F1 and automated diagnostics. [Test manifest](../analysis/vixstory/vixstory_test_manifest.json) · [Audit export and aggregation procedure](../scripts/evaluate_vi.py#L331)

## 5. Comparison with VIMQA and MuSiQue-Ans

The table uses within-benchmark contrasts from the original-prompt transfer track. VixSTORY uses open-book BM25 retrieval over a fixed corpus, VIMQA supplies a fixed candidate set, and the English MuSiQue-Ans development reference uses its own candidate and answer conventions. The VixSTORY transfer run also includes institution and title headers. These comparisons describe the observed systems without isolating a language effect. [Primary comparison artifact](../analysis/cross_benchmark_primary_comparison.json) · [VIMQA report](vimqa_experimental_report.md) · [MuSiQue-Ans stall-stop replay](../analysis/stall_stop_replay_dev.json)

| Measure | VixSTORY test | VIMQA test | MuSiQue-Ans development |
| --- | ---: | ---: | ---: |
| Questions | 1,700 | 1,003 | 2,417 |
| IterCOMP − Raw F1 | +9.53 points | +2.31 points | +11.17 points |
| Pooled context retained | 32.94% | 16.10% | 18.49% |
| IterCOMP F1 / Full Gold or Oracle F1 | 55.24% | 76.98% | 45.34% |
| Oracle − IterCOMP F1 | 8.91 points | 10.81 points | 21.46 points |
| IterCOMP / Raw total LLM tokens | 1.394× | 1.007× | 0.947× |
| Raw → IterCOMP abstention | 94.16% → 65.19% | 28.81% → 17.55% | 84.44% → 60.78% |
| No-progress stops | 13.18% | 38.19% | 73.52% |
| Mean controller iterations | 1.35 | 1.59 | 2.46 |

VixSTORY showed the largest recorded token overhead of the three comparisons despite its shortest mean iteration count. Its controller consumed more than four thousand LLM tokens per question on average. Its Raw arm also had the highest abstention rate among recorded outputs. The joint pattern is consistent with a benefit from presenting shorter evidence to the reader, alongside limited evidence access and expensive controller calls. [Primary comparison artifact](../analysis/cross_benchmark_primary_comparison.json) · [Held-out evaluator report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json)

## 6. Limitations and conclusion

Held-out conclusions apply to the locked BM25@10, original-prompt model stack with source headers and a 256-token generation budget. Other retriever depths, prompt variants, and Qwen were evaluated on validation. Token F1 is a lexical measure, and passage-level retention provides an approximate view of evidence delivery. Subgroups differ in both retrieval coverage and question composition. Document-cluster resampling addresses shared annotated source prefixes, and the sensitivity intervals supplement the primary question-paired results. The unscored blinded packet leaves semantic correctness and institution attribution for subsequent assessment.

On the full VixSTORY test split, stall-aware IterCOMP delivered a **+9.53-point** F1 improvement over Raw while retaining **32.94%** of pooled context. The improvement persisted over questions completed by both arms. The run establishes a reader-context benefit and shows that its full token and latency costs exceeded Raw under this configuration. The **15.88%** complete BM25 coverage, **3.24%** cross-institution IterCOMP F1, and **19.91%** Full Gold Oracle F1 identify substantial room for improvement across retrieval, compression and reading.

## Reproducibility and references

The held-out aggregate report and per-question scores were regenerated from the four merged prediction files and matched the saved results byte for byte. The validation and test bundle members matched their manifests, the pilot and retrieval reports matched the lock fingerprints, and all four generation pilots used the same validation IDs. Dataset access is described on the VixSTORY dataset card. [Held-out report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json) · [Per-question scores](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_per_question.jsonl) · [Test manifest](../analysis/vixstory/vixstory_test_manifest.json) · [Validation manifest](../analysis/vixstory/vixstory_validation_manifest.json) · [Kaggle notebook](../notebooks/run_vi_benchmarks_kaggle.ipynb) · [Dataset card](https://huggingface.co/datasets/ura-hcmut/VixSTORY)

- Long S. T. Nguyen, Tin T. Ngo, Dung N. H. Le, Quynh T. N. Vo, Dung H. Nguyen, Khang N. Le, and Tho T. Quan. 2027. *A Benchmark for Structured Multihop Reasoning in Cross-Institution University Admission Advisory Question Answering*. In *Trends and Applications in Knowledge Discovery and Data Mining*, PAKDD 2026, LNCS 16603, pp. 235–247. First published online 14 July 2026. [Springer](https://link.springer.com/chapter/10.1007/978-981-92-2014-4_19)
- JungMin Yun and YoungBin Kim. 2026. *IterCOMP: Reasoning-aware Adaptive Prompt Compression for Multi-hop Question Answering*. ACL, pp. 33827–33840. [ACL Anthology](https://aclanthology.org/2026.acl-long.1559/)
- Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. 2022. *MuSiQue: Multihop Questions via Single-hop Question Composition*. TACL, 10, pp. 539–554. [ACL Anthology](https://aclanthology.org/2022.tacl-1.31/)
- Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, and Aubrey M. Brueckner. 2026. *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. Used for the source verification and reporting workflow. [arXiv](https://arxiv.org/abs/2609.00065)
