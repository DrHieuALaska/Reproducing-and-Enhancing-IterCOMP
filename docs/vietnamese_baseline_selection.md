# Choosing a Vietnamese IterCOMP baseline

17 December 2026 · VIMQA and VixSTORY

**Keep two explicit references, separated by research goal:**
1. **Strict transfer compression baseline:** use the **Mistral/Llama IterCOMP + stop (`transfer`)** configuration as the shared compression anchor. It remains the only tested configuration whose paired 95% lower bound cleared the prespecified −2.00 F1 margin on both full splits while preserving the [MuSiQue-Ans comparison](../analysis/cross_benchmark_primary_comparison.json).
2. **Primary Vietnamese-adapted system:** use **Qwen3-4B-Instruct-2507 with the v2 R3 pipeline (`qwen-vi-v2`)** for absolute Vietnamese answer quality. On full held-out tests, R3 leads compressed `transfer` by **+24.82 F1 points** on VIMQA (`60.95` vs `36.14`) and **+29.53 F1 points** on VixSTORY (`40.53` vs `11.00`), with zero execution errors across both benchmarks.

For the full stage-by-stage evolution (MuSiQue-Ans → Stall-Aware → Transfer → Qwen v1 → Qwen v2 R3), strengths/weaknesses, and fidelity mapping to the ACL 2026 paper, see [evolution_and_fidelity_analysis.md](evolution_and_fidelity_analysis.md).

| Research question | Reference to use | Reason |
| --- | --- | --- |
| Does zero-adaptation compression preserve quality on both benchmarks? | Transfer + stop against its own Raw | Both full-test intervals clear the −2.00 F1 margin (`+2.31` on VIMQA, `+9.53` on VixSTORY) under the original MuSiQue-Ans stack. |
| Which system has the highest full-test F1 without gold labels? | VIMQA: **Qwen v2 R3 IterCOMP** at **60.95** (Raw 60.40). VixSTORY: **Qwen v2 R3 Raw** at **42.37** (IterCOMP 40.53). | R3 beats both `transfer` and Qwen v1 across every arm and stratum, including non-Boolean VIMQA and minority `không` labels. |
| Does adapted compression beat or match its own strong Raw arm? | [VIMQA R3](../configs/vi_v2/itercomp_vimqa_qwen_vi_v2.yaml) (`+0.55 [−2.16, +3.35]`) and [VixSTORY R3](../configs/vi_v2/itercomp_vixstory_qwen_vi_v2.yaml) (`−1.84 [−2.57, −1.15]`) | Both point estimates improve sharply over Qwen v1 (VIMQA `−0.23 → +0.55`, VixSTORY `−5.77 → −1.84`), but both 95% lower bounds still cross −2.00 (`inconclusive`). |

## Full test results

The [protocol](vietnamese_benchmarks.md) requires the lower bound of the paired 95% interval for compressed minus Raw F1 to exceed **−2 points**, with **at most 50%** pooled context retained. F1 is normalized token overlap on a 0–100 scale before Boolean mapping. Deltas use unrounded means. Gold arms use annotations and serve as diagnostics.

| Test run | Raw | Compressed | Δ F1 [95% CI] | Retrieved Gold | Oracle | Context kept | Total LLM tokens / Raw | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [VIMQA transfer](../analysis/vimqa/test/vimqa_test1003_transfer_report.json) | 33.83 | 36.14 | **+2.31 [+0.16, +4.42]** | — | 46.94 | 16.10% | 1.007× | Pass |
| [VIMQA Qwen v1](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_prompt_report.json) | 32.29 | 32.07 | −0.23 [−2.38, +1.92] | — | 42.99 | 13.98% | **0.532×** | Inconclusive |
| [VIMQA Qwen v2 R3](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_v2_r3_report.json) | 60.40 | **60.95** | +0.55 [−2.16, +3.35] | — | **75.13** | 15.97% | **0.733×** | Inconclusive |
| [VixSTORY transfer](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json) | 1.47 | 11.00 | **+9.53 [+8.58, +10.50]** | 14.13 | 19.91 | 32.94% | 1.394× | Pass |
| [VixSTORY Qwen v1](../analysis/vixstory/test/vixstory_test1700_qwen3_4b_vi_prompt_v2_headers_report.json) | 38.59 | 32.82 | −5.77 [−6.60, −4.94] | 22.26 | 47.91 | 35.54% | 1.056× | Below margin |
| [VixSTORY Qwen v2 R3](../analysis/vixstory/test/vixstory_test1700_qwen3_4b_vi_v2_r3_report.json) | **42.37** | **40.53** | −1.84 [−2.57, −1.15] | **29.80** | **54.17** | 43.25% | 1.445× | Inconclusive |

Transfer uses Mistral-7B-Instruct-v0.3 as controller and Llama-3-8B-Instruct as reader. [Qwen v1](../configs/itercomp_vi_qwen_ablation_vi_prompt.yaml) uses Qwen3-4B-Instruct-2507 for both roles with English prompts plus a Vietnamese output instruction. [Qwen v2 R3](../configs/vi_v2/itercomp_vimqa_qwen_vi_v2.yaml) / [VixSTORY R3](../configs/vi_v2/itercomp_vixstory_qwen_vi_v2.yaml) introduces native Vietnamese prompts with strict refusal rules, `vi_sentencizer`, title-aware BGE-M3 encoding, and bounded exploration (`explore_top_m=2`, `max_explore_passes=1`); VixSTORY R3 additionally enables `group_titles_by_paragraph` and `neighbor_window=1`.

**Context savings still did not reduce wall-clock latency.** Mean compression plus reading time went from `2.01 → 6.08s` (VIMQA transfer), `2.78 → 4.77s` (VIMQA Qwen v1), and `1.45 → 4.56s` (VIMQA Qwen v2 R3). On VixSTORY, the corresponding changes were `4.72 → 13.71s`, `11.95 → 19.23s`, and `11.77 → 23.44s`. Both Qwen VIMQA configurations saved total LLM tokens (`0.532×` and `0.733×` Raw). Context retention uses the pinned Llama-3 tokenizer; total LLM usage sums each model's actual controller and reader tokens (excluding BGE-M3).

### VIMQA · 1,003 questions

- **Qwen v2 R3 dominates absolute quality across all arms and strata.** Compressed R3 led compressed `transfer` by **+24.82 points** `[+21.50, +28.16]` and compressed Qwen v1 by **+28.89 points** `[+25.73, +32.07]`. Even restricted to the **701 non-Boolean questions**, R3 compressed F1 (`57.40%`) beat `transfer` (`51.70%`) by **+5.70 points** `[+2.31, +9.09]` and Qwen v1 (`45.13%`) by **+12.27 points** `[+9.06, +15.42]`. Exact match rose to **46.26%** (vs `21.34%` transfer, `14.36%` Qwen v1).
- **Per-label Boolean accuracy confirms genuine reasoning, not majority-class guessing.** Across the 302 Boolean questions (`248` `đúng`, `54` `không`), R3 compressed EM reached **64.81%** on minority `không` (up from `55.56%` Raw; Oracle `77.78%`; `boolEM 66.67%`) and **70.16%** on `đúng` (up from `65.32%` Raw; Oracle `77.02%`). In contrast, `transfer` scored `0.00%` unmapped EM (`14.81%` / `44.76%` after whole-answer Boolean mapping) and Qwen v1 scored `1.85%` / `0.40%`.
- **Evidence recovery and stall elimination improved markedly.** R3 raised pass-1 sentence recall from `80.77%` to **83.82%** and final sentence recall to **89.18%** (`all_support_sentences = 81.16%`, vs `75.87%` transfer and `72.48%` Qwen v1). Pass-2 immediate stall fell from `52.12%` (Qwen v1) and `17.52%` (`transfer`) to **0.00%**, with `0/666` English-flagged follow-ups, `0` errors, and `0.733×` total LLM tokens. Compression gained **+2.06 points** on 2-paragraph multi-hop questions (`n=618`) and **+5.63 points** on Boolean questions, while dipping `−1.64` on non-Boolean and `−1.88` on 1-paragraph items, leaving the overall paired lower bound just `0.16` points short of the −2.00 threshold (`+0.55 [−2.16, +3.35]`).

### VixSTORY · 1,700 questions

- **Qwen v2 R3 delivers the highest F1 and narrows the compression drop by more than 3×.** Compressed R3 (`40.53%`) beat compressed `transfer` (`11.00%`) by **+29.53 points** `[+28.41, +30.68]` and compressed Qwen v1 (`32.82%`) by **+7.71 points** `[+6.79, +8.61]` — more than double its Raw gain over v1 (`+3.78 [+3.09, +4.48]`). As a result, the compression benefit `Δ(IterCOMP − Raw)` improved by **+3.93 points** `[+2.95, +4.88]`, shrinking the drop from `−5.77 [−6.60, −4.94]` to **−1.84 [−2.57, −1.15]** (refusal-zeroed: **−1.70 [−2.44, −0.98]**). Execution errors dropped to **0/1,700 across all four arms** (vs `74/5/6/0` in `transfer` and `0/2/0/0` in Qwen v1), and Raw-answered → Compressed-abstained flips halved from `198` to `99`.
- **Transfer's `+9.53` pass still comes from Raw collapse.** Llama-3 abstained on `94.16%` of recorded Raw outputs (`65.19%` after compression) and rejected `74` Raw inputs for exceeding 8,192 tokens (`+9.88` on the `1,624` jointly completed questions).
- **Stage-1 BM25@10 drives both the Oracle gap and R3's token overhead.** [Validation retrieval](../analysis/vixstory/vixstory_retrieval_validation.json) selected `BM25@10` (`45.53%` validation Recall@10 vs `40.79%` hybrid@10; `BM25@15` reached `49.59%` but pushed 32/246 contexts over 7,936 tokens). On test, `BM25@10` Recall@10 fell to **33.05%**: only `270/1,700` (`15.88%`) pools held all gold passages, `796` (`46.82%`) held some, and `634` (`37.29%`) held none (with `0/976` complete cross-institution pools).
  - On the **270 complete pools (`all`)**, R3 stopped as `answerable` on **94.1%**, averaged **1.18 iterations**, retained **30.1%** context, and **saved 25% total LLM tokens (`0.75×` Raw)** (`Raw 62.24% → Base 60.63%`, `RG 63.72%`, `Oracle 63.60%`).
  - On the **1,430 incomplete pools (`partial`/`none`)**, the controller rationally refused to stop early and hit `max_iterations=3` on **846 of the 860 total cap-stops (98.4%)**, pushing overall retention to `43.25%` and total LLM tokens to `1.445×` Raw (`1.50×` on `partial`, `1.66×` on `none`). Even with `neighbor_window=1`, `gold_passage_char_coverage` is `72.15%`, showing that ~28% of dense regulation clauses are still pruned.

## Validation pilots

Each dataset used the same 60 IDs across configurations. The language lock added Vietnamese output instructions to the transfer prompts. Qwen v1 used those prompts with both models replaced. V2 introduced native Vietnamese prompts, `vi_sentencizer`, title-aware encoding, and one bounded exploration pass; VixSTORY v2 also groups headers by paragraph and expands ±1 neighboring sentences. All VixSTORY rows except the first use source headers.

| Pilot | Raw | Compressed | Δ F1 [95% CI] | Retrieved Gold | Oracle | Context kept | Total LLM tokens / Raw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [VIMQA transfer](../analysis/vimqa/pilot/vimqa_val_pilot60_transfer_report.json) | 22.91 | 24.36 | +1.45 [−5.96, +8.98] | — | 38.61 | 15.84% | 0.931× |
| [VIMQA language lock](../analysis/vimqa/pilot/vimqa_val_pilot60_vi_prompt_report.json) | 24.54 | 29.14 | +4.61 [−2.28, +12.05] | — | 39.13 | 15.75% | 1.013× |
| [VIMQA Qwen v1](../analysis/vimqa/pilot/vimqa_val_pilot60_qwen3_4b_vi_prompt_report.json) | 24.19 | 22.08 | −2.11 [−11.59, +6.99] | — | 35.19 | 13.11% | 0.476× |
| [VIMQA Qwen v2 R3](../analysis/vimqa/pilot/vimqa_val_pilot60_qwen3_4b_vi_v2_r3_report.json) | 56.94 | **59.20** | +2.26 [−12.75, +17.10] | — | **74.18** | 15.11% | 0.661× |
| [VixSTORY transfer, no headers](../analysis/vixstory/pilot/vixstory_val_pilot60_transfer_v1_no_headers_report.json) | 3.27 | 21.06 | +17.79 [+10.63, +25.44] | 16.33 | 18.75 | 24.96% | 1.001× |
| [VixSTORY transfer, headers](../analysis/vixstory/pilot/vixstory_val_pilot60_transfer_v2_headers_report.json) | 5.91 | 18.22 | +12.32 [+5.65, +19.24] | 21.01 | 23.01 | 27.22% | 1.021× |
| [VixSTORY language lock](../analysis/vixstory/pilot/vixstory_val_pilot60_vi_prompt_v2_headers_report.json) | 4.91 | 19.76 | +14.85 [+8.80, +21.32] | 23.76 | 26.08 | 27.60% | 1.121× |
| [VixSTORY Qwen v1](../analysis/vixstory/pilot/vixstory_val_pilot60_qwen3_4b_vi_prompt_v2_headers_report.json) | 42.21 | 40.22 | −1.99 [−6.70, +2.25] | 32.30 | 45.35 | 27.74% | 0.698× |
| [VixSTORY Qwen v2 R2](../analysis/vixstory/pilot/vixstory_val_pilot60_qwen3_4b_vi_v2_r2_report.json) | **47.45** | **47.48** | +0.04 [−2.20, +2.37] | **45.83** | **53.84** | 32.67% | 0.914× |
| [VixSTORY Qwen v2 R3](../analysis/vixstory/pilot/vixstory_val_pilot60_qwen3_4b_vi_v2_r3_report.json) | 44.72 | 44.05 | −0.66 [−4.91, +3.43] | 38.54 | 51.55 | 32.67% | 0.914× |

### R2 vs R3 refusal hardening on VixSTORY pilot

R2 achieved higher raw F1 on the 60-row VixSTORY pilot because Qwen frequently emitted Vietnamese refusal preambles before `INSUFFICIENT_INFORMATION`, gaining accidental lexical overlap on empty contexts. R3 tightened the reader abstention prompt and expanded [metrics.py](../src/vi_benchmark/metrics.py) `REFUSAL_PREFIXES` while keeping identical compressed contexts on all 60 IDs:

| VixSTORY pilot diagnostic | R2 | R3 |
| --- | ---: | ---: |
| Exact `INSUFFICIENT_INFORMATION` on 20 empty Retrieved Gold contexts | 4/20 | **16/20** |
| Any detected refusal on those same inputs | 17/20 | **18/20** |
| Raw F1 with refusals zeroed | 44.02 | 42.44 |
| Compressed F1 with refusals zeroed | 43.65 | 41.81 |
| Compressed minus Raw with refusals zeroed | −0.36 | −0.63 |

On the full 1,700-question VixSTORY R3 test, `Retrieved Gold` abstention on the `634` zero-gold pools reached **85.33%**, and refusal-zeroed F1 tracked raw F1 within `0.74–0.89` points (`Raw 41.48%`, `Base 39.79%`, `Δ = −1.70 [−2.44, −0.98]`).

## Recommended next experiments

1. **Upgrade Stage-1 retrieval on VixSTORY (outside the frozen BM25@10 pool).** Because `Oracle − RG = +24.37 points` dwarfs `Raw − Base = 1.84 points` and incomplete pools cause `98.4%` of R3's `max_iterations` stops, improving Stage-1 coverage (e.g., query decomposition or multi-query hybrid reranking) is the highest-leverage next step.
2. **Component ablation on validation.** Because Qwen v2 R3 changed prompts, sentencizer, title-aware BGE-M3, bounded exploration, and (on VixSTORY) `neighbor_window=1` together, run targeted ablations on validation (first-pass only vs bounded explore; `neighbor_window=0` vs `1`) to isolate each component's marginal contribution.
3. **Human/blinded factual audit on R3 outputs.** The existing [blinded audit](vietnamese_benchmarks.md#blinded-review-and-cross-benchmark-report) covers `transfer` only; lexical F1 cannot verify numeric thresholds, subject combinations, or cross-institution facts in admissions regulations.

## Verification

All six full held-out test reports (`vimqa` transfer / Qwen v1 / Qwen v2 R3; `vixstory` transfer / Qwen v1 / Qwen v2 R3) and all ten validation pilots were verified directly against their saved `analysis/` JSON reports and `per_question.jsonl` files, confirming matching IDs, zero missing rows, and exact metric recomputation. Cross-configuration contrasts use 10,000 paired bootstrap resamples with seed 42 over per-question differences.
