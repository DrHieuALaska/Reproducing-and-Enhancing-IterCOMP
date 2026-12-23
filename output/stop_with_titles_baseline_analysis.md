# MuSiQue IterCOMP + stop with paragraph titles

This report records the title-enabled answer-only control. See the [final takeaway](final_takeaway.md) for the current reader and held-out results.

## Summary

The current baseline scores **18.96 answer F1 on calibration** and **20.22 on held-out evaluation**. The archives show two intervention points. Calibration retained all verified evidence for 21 of 52 fully labelled questions, and the reader abstained on 7 of those 21. Start with a reader-only ablation on the saved title-enabled contexts. Test bridge-grounded follow-ups as the main retrieval experiment, with a budgeted sentence-neighbor expansion as a cheap comparison.

## Baseline results

| Run | Questions | EM | Answer F1 | Paragraph support F1 | All gold paragraphs represented | Reader abstentions |
|---|---:|---:|---:|---:|---:|---:|
| Calibration, historical no-title control | 150 | 10.00 | 13.96 | 39.20 | 59/150 | 106/150 |
| Calibration, titles | 150 | 14.00 | 18.96 | 46.88 | 67/150 | 91/150 |
| Held-out evaluation, titles | 2,417 | 14.81 | 20.22 | 47.04 | 1,256/2,417 | 1,398/2,417 |

The paired calibration change was **+5.00 F1 points** (95% paired question bootstrap interval +1.43 to +9.00, 10,000 resamples). Nine questions gained exact match and three lost it. One historical blank earned scorer credit, giving a +5.66 F1-point change if blank predictions receive zero credit in both arms. Titles changed both sentence ranking and rendered context, so this gain belongs to the combined intervention. There is one title-enabled arm in the supplied evaluation archive.

On evaluation, 2-, 3-, and 4-hop answer F1 was **26.54, 15.43, and 9.69**, respectively. Complete gold-paragraph representation declined from **62.9% to 49.1% to 23.5%**, while abstention rose from **45.1% to 68.3% to 77.5%**. The evaluation split has 1,252 two-hop, 760 three-hop, and 405 four-hop questions. Calibration uses 50 of each, so the aggregate scores reflect different hop mixes.

| Run | Mean reader context tokens | Mean total LLM tokens | Mean controller calls | Mean per-question time |
|---|---:|---:|---:|---:|
| Calibration, no titles | 439 | 2,420 | 2.62 | 9.84 s |
| Calibration, titles | 508 | 2,411 | 2.26 | 9.02 s |
| Evaluation, titles | 490 | 2,408 | 2.34 | 9.29 s |

Evaluation compression accounted for 8.24 s per question and reading for 1.05 s. All three runs had zero recorded compression/reader errors and zero reader output-cap hits. Every blank corresponded to the reader's explicit `INSUFFICIENT_INFORMATION` output.

## What is failing

### Evidence is lost both across paragraphs and within them

| Calibration evidence measure | No titles | Titles |
|---|---:|---:|
| Verified body-only hops retained | 199/291 | 206/291 |
| Title-dependent sentence sets retained | 8/26 | 18/26 |
| Title-dependent hops usable in rendered context | 0/26 | 18/26 |
| All verified hops usable | 199/317 | 224/317 |
| Complete verified chains usable | 13/52 | 21/52 |

Title-enabled coverage was **70.7% per verified hop** and **40.4% per fully labelled chain**. In the paired chain comparison, 10 gained coverage and two lost it. The 133 unresolved hops stay outside the verified-hop denominator. Only 52 of the 150 questions have every hop verified, and held-out evaluation has paragraph labels only. [Sentence-label audit](../docs/calibration_sentence_labels_title_audit.md)

- Of **93 missed verified hops**, **63** had zero retained sentences from their annotated gold paragraph and **30** had at least one. Twenty misses retained part of an accepted multi-sentence set. Among the 61 verified hops for which every accepted set needed multiple sentences, only 27 were fully covered.
- First-pass coverage was **193/317 hops and 11/52 chains**, increasing to **224/317 and 21/52** after iteration. The first hop had **104/118** verified hits across hop lengths, compared with **58/101** on hop 2. Four-hop questions retained just **14/31** verified second hops.
- In `2hop__401484_135138`, the run kept the sentence identifying Oscar Wilde as the author and a sentence about his mother's ancestry. It dropped `p4_s0`, the sentence that names Jane Wilde, and answered “Oscar Wilde.” In `2hop__360151_71652`, it kept the 2018 Malaysian election title and the sentence giving Pakatan Harapan's seat count. It dropped the next sentence that establishes the alliance had enough seats to form a government and abstained.

### The reader also fails with the verified evidence present

| Title-enabled calibration group | Questions | Exact answers | Answer F1 | Abstentions |
|---|---:|---:|---:|---:|
| All verified hops retained | 21 | 7 | 43.65 | 7 |
| Fully labelled, at least one hop missing | 31 | 2 | 16.03 | 18 |
| At least one unresolved hop label | 98 | 12 | 14.59 | 66 |

On evaluation, **532/1,174 (45.3%)** questions with every gold paragraph represented and a normalized gold answer or alias phrase in context still drew an abstention. The same diagnostic is **31/62 (50.0%)** on calibration. The phrase check uses whole normalized tokens. It can count an answer in a distractor, and paragraph presence can coexist with a missing evidence sentence. The 7 abstentions in the fully retained verified-chain group offer stronger evidence for a reader-side intervention. That group verifies decomposed hops and includes questions whose wording or answer aliases may still complicate reading.

For example, `2hop__775709_160978` retains both the sentence locating Ameer Sachet's birthplace in Baghdad and the sentence identifying Baghdad as a center for studying Islamic mathematics. Llama still returned the abstention sentinel. Across all 21 complete-chain cases, seven other responses were nonblank and missed exact match. That group includes partial-credit responses, so report F1 and review ambiguous answers alongside EM.

### Stalls point to query or ranking problems

**111/150 calibration** and **1,767/2,417 evaluation** questions stopped with no new IDs. On evaluation, **949 of those 1,767 stalls** used a query that was distinct by the exact normalized trace key, yet every above-threshold hit was already selected. Only 115 reached the cap. The controller also marked 535 questions answerable, including 244 with a missing gold paragraph and 151 where the reader subsequently abstained. Those counts measure controller/reader disagreement and coverage, with sentence-level sufficiency established only on the labelled calibration subset.

I replayed fixed, logged rankings offline to compare two final-context additions. For each omitted sentence, I used its best rank across saved passes, breaking ties by source order. Adding up to three immediate same-paragraph neighbors per question restored **15 verified hops and three chains** with **2.82** added sentences per question. Adding up to three unrestricted best-ranked omitted sentences restored **14 hops and two chains**, at **3.00** sentences per question. The similar small gains give a low-cost control for a bridge experiment. These are evidence-coverage results using the archived queries and title-bearing sentence IDs. The terminal no-progress pass lacks a full ranking in the export, and the replay has no new controller decisions, token timings, or answer predictions.

## Which research ideas fit

1. **Reader prompt and explicit evidence attribution, sections 8–9.** First rerun only reading on the 150 saved title-enabled contexts with the pinned Llama. Compare the original prompt, the original prompt with only the explicit abstention instruction removed, and a prompt that identifies the relevant facts using retained sentence IDs before returning a separately parsed concise answer. Track new correct answers, lost correct answers, unsupported answers, abstention, citation validity, and token cost. The repository's historical no-title reader-only ablation already moved from **13.96 to 26.76 F1** on those older fixed contexts when the abstention instruction was removed. That motivates testing the current contexts. For attribution, the paper's gains come from a multitask, data-augmented training setup, so a prompted citation arm is a new hypothesis. [Historical reader audit](https://github.com/DrHieuALaska/Reproducing-and-Enhancing-IterCOMP/blob/76c1316d9ad9c01a5c6eb78b2d347fc441026849/analysis/reader_calibration_audit/audit.json) · [Making Long-Context Language Models Better Multi-Hop Reasoners](https://aclanthology.org/2024.acl-long.135/)
2. **Bridge-grounded follow-up, sections 1–2 and 5.** Ask for the unresolved relation anchored to a concrete entity supported by the retained text. As an initial targeted arm, allow one rewrite after the first stall within the five-pass cap, using the same P90 scorer. Audit where existing bridge memory helps with the [frozen 38 calibration decisions](https://github.com/DrHieuALaska/Reproducing-and-Enhancing-IterCOMP/blob/76c1316d9ad9c01a5c6eb78b2d347fc441026849/data/benchmark/calibration/bridge_followup_cases_stop_with_titles.json). In 23 of those selected cases the existing follow-up placed a full target evidence set in the artifact's “far” band. Use the probe for diagnosis and the full 150-question calibration split for paired model selection. Supply only model-derived bridge entities during ordinary inference. IRCoT's gains on MuSiQue were measured against one-shot retrieval, while this baseline already retrieves iteratively. [Bridge memory config](https://github.com/DrHieuALaska/Reproducing-and-Enhancing-IterCOMP/blob/76c1316d9ad9c01a5c6eb78b2d347fc441026849/configs/itercomp_stall_stop_bridge_memory.yaml) · [IRCoT](https://aclanthology.org/2023.acl-long.557.pdf)
3. **Context-aware sentence selection, section 7.** The partial-set misses motivate testing the neighbor arm above, especially on pronouns, lists, and multi-sentence facts. Report token cost and compare against unrestricted additions at the same sentence or token budget. EXIT Table 11 gives 11.3 F1 versus 10.3 for its original-doc condition. The comparison varies by compressor, including 10.1 for RECOMP-Extr and 11.8 for RECOMP-Abst. [EXIT, Appendix C.4](https://arxiv.org/html/2412.12559v3#A3.SS4)
4. **Evidence position and a thinking reader, section 8.** Test position by keeping IDs and text fixed and varying only presentation order in a labelled oracle diagnostic. Use the existing 39-case sentence-oracle file for a separate gold-assisted reader check. Current reader contexts average roughly 500 tokens, so position remains a hypothesis. The newer Weakest Link revision still finds benefits from gold-guided attention on MuSiQue with Qwen3-8B-Think, and its gold-only results for that model cover only 2-hop MuSiQue. A reader checkpoint swap is a separate later arm. [Sentence oracle v3](https://github.com/DrHieuALaska/Reproducing-and-Enhancing-IterCOMP/blob/76c1316d9ad9c01a5c6eb78b2d347fc441026849/data/benchmark/calibration/sentence_oracle_inputs_v3.jsonl) · [Lost in the Middle, and In-Between](https://arxiv.org/abs/2412.10079) · [Weakest Link Effect, v2](https://arxiv.org/html/2601.12499v2)
5. **Answerability, graphs, supervised retrieval, and RL, sections 3–6 and 9–10.** Use MuSiQue-Full as a separate answerability evaluation if you keep or relax abstention. Measure false answers on its unanswerable counterparts and coverage versus accuracy on answerable questions. Beam Retrieval's reported 69.2 answer F1 and 91.4 support F1 are on MuSiQue-Ans test under supervised training. A small beam of alternative queries is relevant once you know whether a single bridge rewrite works. Graph construction and RL would change more of the system before the reader and ranking effects are measured. [MuSiQue](https://arxiv.org/abs/2108.00573) · [Beam Retrieval, Table 4](https://arxiv.org/html/2308.08973v2)

The IterCOMP paper's 27.36 F1 is a useful reproduction reference within its own comparison, where it reports 19.92 F1 for raw documents. For decisions here, compare each candidate directly with the titled stop baseline on matched IDs. [IterCOMP, Table 3](https://aclanthology.org/2026.acl-long.1559.pdf)

## Experiment and audit details

Compare the original and chosen reader prompt on both the original and chosen experimental retrieval contexts. This gives the reader-only, retrieval-only, and combined effects. Preserve the control's title access, source order, P90, and five-pass cap in [the baseline config](../configs/itercomp_stall_stop_with_titles.yaml). Use separate experimental configs. Measure paired answer EM/F1, newly correct and newly wrong predictions, abstentions, errors, verified-hop and full-chain coverage on calibration, paragraph coverage on both splits, reader and total LLM tokens, and per-question runtime. Freeze the chosen configuration on calibration before running the matched held-out comparison.

Both supplied title-enabled archives pin BGE-M3 `5617a9f61b028005a4858fdac845db406aefb181`, Mistral-7B-Instruct-v0.3 `c170c708c41dac9275d15a8fff4eca08d52bab71`, and Meta-Llama-3-8B-Instruct `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`. They share the archived prompt hashes, which match [the controller prompt](../src/itercomp/prompts/controller.txt) and [the reader prompt](../src/itercomp/prompts/reader.txt). The controller emits an answerability judgment and one missing-information query. The reader emits a concise answer or the abstention sentinel.

I checked the prediction SHA-256 digests, manifest order, and archived input, gold, and calibration-label hashes. I recomputed answer F1 and reproduced the per-question sentence-support reports with the [repository scorer](../scripts/score_sentence_support.py), enabling title credit for the title-rendering arm. The archive audit and ranking replay ran offline with no new model inference. The proposed experiments have yet to establish answer gains on the title-enabled baseline.
