# Calibration sentence evidence

This annotation covers the existing 150-question MuSiQue-Ans calibration split and all 450 decomposition hops. It uses the source paragraphs and sentence segmentation archived with the reproduced calibration run. Repeated questions about the same fact in the same source text were reviewed as one case and mapped back to their question-local sentence IDs. There are 403 distinct cases.

The second review checked each recorded evidence set against its resolved sub-question, using only the selected sentence bodies and, where required, the title. When an entity, relation, or time constraint was missing, the entire annotated paragraph was checked for a repair. The review moved 20 hop instances to `unresolved` and corrected the evidence sets of four more. For example, the Boeing 747-8 passage names the aircraft's developer and leaves its manufacturer unnamed. The John Hancock hop now includes both the sentence that names the office of president of Congress and the sentence linking Hancock's presidency to the signing.

| Hop status | Count | Meaning |
| --- | ---: | --- |
| `verified` | 289 | At least one set of sentence bodies supports the resolved sub-question and its answer. |
| `title_required` | 25 | The reviewed evidence needs the annotated paragraph title to supply a subject or scope. |
| `unresolved` | 136 | The annotated source leaves the requested relation unverified. See the recorded reason and inspected sentences. |

Of the 289 body-verified hops, 51 require more than one sentence in every recorded evidence set. Twelve have more than one body-only alternative. For example, the Marvin Gaye parentage hop needs `p14_s0` and `p14_s1` together because the sentencizer cut the sentence near his father's abbreviated name. The Charles Dickens screenwriter hop remains unresolved because its paragraph credits him as the author of the source novella.

## Label files

- [sentence_labels.jsonl](../data/benchmark/calibration/sentence_labels.jsonl) contains one record per calibration question. Each hop includes the original and resolved wording, source paragraph, answer, review status, and exact source text and character offsets for the recorded sentence IDs. `phrase_candidate_ids` are normalized text matches used as clues during review. `reviewed_sentence_ids` are diagnostic spans for unresolved hops. Each object in `evidence_sets` is one sufficient alternative. Every ID inside the object is required together. The scope is each hop's annotated source paragraph. Evidence elsewhere in the passage pool can also be valid.
- [sentence_oracle_inputs.jsonl](../data/benchmark/calibration/sentence_oracle_inputs.jsonl) contains normal inference inputs for 38 questions. Each context contains one smallest choice of reviewed sentence sets in original document order. The `reader_oracle_sentence_ids` field in the labels records that choice. Ties use source order. There are 40 questions with body evidence for all decomposed hops. Two were excluded from the reader file after checking the composed question and are marked with `reader_oracle_exclusion`. The 38 oracle questions include 22 two-hop, 7 three-hop, and 9 four-hop questions.

The gold file supplies earlier-hop answers when resolving sub-question placeholders for annotation. Use sentence labels offline for scoring. Give the controller the original input-only calibration file. The reader oracle gets the original question and the verified sentence bodies through the existing raw reader configuration.

## Controller test

Run the controller on the usual calibration inputs, then score its final `selected_evidence_ids`. A hop is covered when all sentences in at least one of its body-only evidence sets are present. The scorer reports both covered hops and questions with a complete chain. It checks sentence text and character offsets against the run catalog, so it expects the original sentence segmentation. Title-required and unresolved hops have no body-only coverage score. They remain visible in the per-question output.

```powershell
python scripts/score_sentence_support.py --predictions results/calibration_variant/predictions.jsonl --out results/calibration_variant/sentence_support.json
```

The scorer also accepts a compression-only JSONL in `--predictions`. With the revised labels, the frozen `stop` replay covered **195 of 289** body-verified hops, and **10 of 40** questions with body evidence for every hop had a complete retained chain. The replay dropped 112 first stalls and preserved all archived contexts and answers. You can reproduce the coverage from its saved source export.

```powershell
python scripts/score_sentence_support.py --predictions ../original_itercomp_results/itercomp_runs_export_calibration.zip --member calibration_itercomp_itercomp_llama_mistral_full/predictions.jsonl
```

## Reader-only test

Run the oracle input through the existing raw reader path. The raw path passes the supplied text directly to the reader, so the only supplied context here is the verified sentence bodies. Use the original Llama reader prompt and checkpoint when comparing against `stop`. The archived `Meta-Llama-3-8B-Instruct` model resolved to `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`.

```powershell
python scripts/run_experiment.py --stage both --method raw --config configs/raw_documents.yaml --inputs data/benchmark/calibration/sentence_oracle_inputs.jsonl --output-dir results/calibration_sentence_oracle_rechecked
python scripts/evaluate_run.py --gold data/benchmark/calibration/gold.jsonl --predictions results/calibration_sentence_oracle_rechecked/predictions.jsonl --out results/calibration_sentence_oracle_rechecked/reports --allow-partial
```

Use answer EM, answer F1, and abstention counts for the reader comparison. On these **same 38 IDs**, the archived reader on `stop` context had **6 exact answers (15.79% EM)**, **24.21% F1**, and **21 abstentions**. The subset represents questions with reviewable body-only chains. The raw reader command and scoring passed on all 38 inputs with the repository mock backend. The Llama sentence oracle still needs to be run on the GPU.

The calibration gold SHA-256 is `dc20ff955d00cb5f79b955abe1cb34c3f916297a9aac4fbeea9ab517d81c57f3`. The archived calibration prediction JSONL SHA-256 is `6a698b479fa3799f0aca0e5908c2a0f000f3d8c579eca93bf6ce07eaf5942238`.
