# Vietnamese multi-hop QA benchmarks

The primary comparison transfers IterCOMP with `stall_policy: stop` to VIMQA and VixSTORY. Run Raw, IterCOMP + stop, and the dataset’s oracle with the matched reader and original abstention prompt. The English anchor is the original-prompt MuSiQue-Ans development set of 2,417 questions. The stop replay, matched reader scores, and timing estimate are documented in [the stall-stop replay](../analysis/stall_stop_replay_dev.json).

Use Python 3.10 or later, and run the commands from the repository root. Install `requirements-vi.txt` for CPU preparation and scoring. Install `requirements-gpu.txt` as well on the CUDA host, retaining its CUDA PyTorch. Authenticate to Hugging Face with access to Llama-3 before GPU execution. VixSTORY uses the author’s gated release under its non-commercial research terms. Cite Le et al. (LREC 2022) and Nguyen et al. (AMI at PAKDD 2026) when reporting results. [VIMQA release](https://huggingface.co/datasets/nguyenlab/vimqa) · [VixSTORY release](https://huggingface.co/datasets/ura-hcmut/VixSTORY)

The [Kaggle notebook](../notebooks/run_vi_benchmarks_kaggle.ipynb) supports mounted Parquet files, validation retrieval, two T4 shards, resumable compression and reading, artifact archives, merging, and scoring.

## CPU preflight

Obtain VIMQA’s `data/{validation,test}-00000-of-00001.parquet` and `gold_only/{validation,test}-00000-of-00001.parquet` from release revision `90a62d96d6577fab170198fd2706f31a50524cac`. Obtain VixSTORY’s `data/{validation,test}.parquet` and `corpus/corpus.parquet` from the author’s release. The examples use the Download folder for VixSTORY and an explicit local root for the VIMQA release.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-vi.txt -e .
vi=data/raw/vi
vimqa_release=/path/to/vimqa-release
vixstory_release="$HOME/Downloads"

python scripts/prepare_vi.py vimqa --split validation \
  --qa "$vimqa_release/data/validation-00000-of-00001.parquet" \
  --gold-only "$vimqa_release/gold_only/validation-00000-of-00001.parquet" \
  --output "$vi/vimqa/validation"

python scripts/prepare_vi.py vimqa --split test \
  --qa "$vimqa_release/data/test-00000-of-00001.parquet" \
  --gold-only "$vimqa_release/gold_only/test-00000-of-00001.parquet" \
  --validation-bundle "$vi/vimqa/validation" --output "$vi/vimqa/test"

for split in validation test; do
  python scripts/prepare_vi.py check-vixstory --split "$split" \
    --qa "$vixstory_release/$split.parquet" --corpus "$vixstory_release/corpus.parquet"
done

python -m unittest -v
```

VIMQA keeps the ten release paragraphs in order, joining each paragraph’s sentences with one ASCII space. `sentence_map.jsonl` contains half-open character offsets in the stored paragraph text. Both releases are joined by question ID, so repeated question strings remain separate. `gold.jsonl` retains the release answer and supporting sentence IDs, plus the paragraph labels the existing Oracle expects. Preparation verifies exact reconstructed paragraph texts and order against `gold_only` and loads the generated pool with the runner’s strict schema. Context bands use the validation median of 4,677 source characters, excluding separator characters and titles. The fixed 60-row pilot balances canonical boolean status, labeled paragraph count, and the length band. The 10-row dry run prioritizes a canonical boolean, a title with several annotated sentences, and a normalized duplicate question pair when present. It fills the remaining slots from the fixed pilot IDs.

VixSTORY checks all 3,462 corpus passages and the inline ID order, text, title, and institution for every gold link. The release has `CH` and `GEN` passage suffixes with optional `-A` variants. The document prefix excludes these suffixes. Bundle manifests record source and generated file SHA-256 checksums and fixed subset sizes. Keep the manifests with the run outputs.

## Freeze VixSTORY retrieval

Compare both retrievers on all 246 validation questions before materializing a pilot pool. BM25 uses accent-preserving Unicode word tokens. Hybrid retrieval uses normalized dense and sparse dot products from the pinned BGE-M3 encoder in a 0.6/0.4 sum. Both index corpus text without titles and break score ties by stable passage ID. The scorer compares each ranking at K=10 and K=15. A CPU-only `--bm25-only` diagnostic is available. The full comparison is required to freeze a pool.

```bash
python scripts/prepare_vi.py compare-retrieval \
  --qa "$vixstory_release/validation.parquet" --corpus "$vixstory_release/corpus.parquet" \
  --output "$vi/vixstory/retrieval_validation.json"

retriever=hybrid
k=10
python scripts/prepare_vi.py vixstory --split validation \
  --qa "$vixstory_release/validation.parquet" --corpus "$vixstory_release/corpus.parquet" \
  --retrieval-report "$vi/vixstory/retrieval_validation.json" --retriever "$retriever" --k "$k" \
  --output "$vi/vixstory/validation" --retrieved-gold
```

Select the retriever and K using validation Recall@K, full-support coverage, zero-support coverage, and the context budget. The command defaults to hybrid@10 and checks the selected validation ranking order against the comparison. Save the justification with the pilot review. The frozen input file uses integer IDs in retrieval order. Its sidecar stores the score, rank, corpus ID, source institution, document prefix, and amortized per-question retrieval time. Retrieval receives only IDs and question strings alongside corpus text.

## Run the dry run and pilot

Use `configs/itercomp_vimqa.yaml` and `configs/itercomp_vixstory.yaml` for Track 1. They inherit the stall-aware base and pin the BGE-M3, Mistral, and Llama revisions from the plan. The VIMQA reader cap is 64 tokens. VixSTORY starts at 256. Repeat matched VixSTORY validation arms with `--reader-max-new-tokens 384` or `--include-context-titles` when testing those settings. Include chosen overrides in every stage and arm. The headers are rendered from the stored `[Institution | Title]` field. Use full traces for score replay.

The shell function below uses separate resumable stages with a distinct output directory per arm. Use a CUDA host for the full sequence. The Raw and Oracle compression commands can also run separately on CPU.

```bash
run_arm() {
  local arm="$1" method="$2" inputs="$3"
  shift 3
  python scripts/run_experiment.py --stage compress --method "$method" --inputs "$inputs" \
    --config "$config" --output-dir "$run/$arm/compress" --resume "${subset_flags[@]}" "${profile_flags[@]}" "$@" &&
  python scripts/run_experiment.py --stage read --inputs "$inputs" \
    --config "$config" --output-dir "$run/$arm/read" --resume "${subset_flags[@]}" "${profile_flags[@]}" \
    --compression-results "$run/$arm/compress/compression_results.jsonl"
}

dataset=vimqa                      # or vixstory
subset=dry_run                     # then pilot
bundle="$vi/$dataset/validation"
config="configs/itercomp_$dataset.yaml"
run="$vi/runs/$dataset/transfer/$subset"
subset_flags=(--sample-ids "$bundle/${subset}_ids.json")
profile_flags=()                   # e.g. (--reader-max-new-tokens 384 --include-context-titles)

run_arm raw raw "$bundle/inputs.jsonl"
run_arm baseline itercomp "$bundle/inputs.jsonl"
if [ "$dataset" = vimqa ]; then
  run_arm oracle oracle "$bundle/inputs.jsonl" --oracle-gold "$bundle/gold.jsonl"
else
  run_arm oracle raw "$bundle/full_gold_inputs.jsonl"
  # Optional reader-only arm. It preserves empty contexts for zero-support rows.
  run_arm retrieved_gold raw "$bundle/retrieved_gold_inputs.jsonl"
fi

python scripts/evaluate_vi.py score --bundle "$bundle" --subset "$subset" \
  --raw "$run/raw/read/predictions.jsonl" --baseline "$run/baseline/read/predictions.jsonl" \
  --oracle "$run/oracle/read/predictions.jsonl" --output "$run/evaluation"
```

For the optional arm, pass `--retrieved-gold "$run/retrieved_gold/read/predictions.jsonl"` to the evaluator. Omit `--subset` and use empty `subset_flags` for a full validation run. VixSTORY’s Full Gold Oracle supplies all corpus gold passages in inline order through the Raw path. VIMQA’s Oracle uses the same pool and the existing isolated paragraph selector.

## Review and lock the pilot

Inspect the six diagnostic sections in `report.json` and the trace rows. Compare first-pass, added support, truncations, and dense-only versus hybrid replay. Replay uses the observed query sequence including the attempted stall pass and recomputes percentile selections. Check controller parses and warnings, manually spot-check follow-up language, inspect stalls against evidence coverage, and review literal sentinels and likely refusal translations. Compare the reader output cap with the target of fewer than 5% cap hits and review actual controller-plus-reader tokens against Raw. Controller call savings versus the five-pass cap include early answerable stops.

Use Track 1 if the pilot supports unchanged transfer. For severe language drift, sentinel translation, or controller-language breakdown, retain the Track 1 pilot and run the same validation IDs with `configs/itercomp_vimqa_vi_prompt.yaml` or `configs/itercomp_vixstory_vi_prompt.yaml`. Score these with `--track vi-prompt`. The Qwen3-4B model ablation uses `configs/itercomp_vi_qwen_ablation.yaml` and `--track qwen-ablation`. The Qwen ablation with the Vietnamese prompt uses `configs/itercomp_vi_qwen_ablation_vi_prompt.yaml` and `--track qwen-ablation-vi-prompt`. Set the VixSTORY reader cap explicitly for both Qwen profiles. Context retention uses the pinned Llama tokenizer. LLM usage uses each backbone's actual token counts.

```bash
python scripts/evaluate_vi.py lock-pilot \
  --transfer-report "$run/evaluation/report.json" \
  --review "Record the six probe findings, selected settings, and the rationale." \
  --output "$vi/$dataset/pilot_lock.json"
```

Here `run` must point to the Track 1 pilot or full validation run. Supply `--selected-report PATH` when the selected adaptation or ablation has been evaluated on the same bundle and IDs. The lock records the review and exact context formatting, reader cap, prompt hashes, and retriever choice. Use a distinct evaluation directory for each profile.

## Held-out execution and analysis

Materialize VixSTORY test only after the pilot lock. Keep the previously selected retriever and K.

```bash
python scripts/prepare_vi.py vixstory --split test \
  --qa "$vixstory_release/test.parquet" --corpus "$vixstory_release/corpus.parquet" \
  --retrieval-report "$vi/vixstory/retrieval_validation.json" --retriever "$retriever" --k "$k" \
  --validation-bundle "$vi/vixstory/validation" --pilot-lock "$vi/vixstory/pilot_lock.json" \
  --output "$vi/vixstory/test" --retrieved-gold
```

To pre-register a quota-limited VixSTORY tranche, add `--priority-size 600` (or a larger feasible size) when materializing test. Its IDs are stratified by annotated hop and scope. Use the generated `priority_ids.json` for all arms and `--subset priority` for its preliminary report. Finish `remaining_ids.json` before reporting the full split. For two T4s, use disjoint JSON ID shards of the same input file. Launch separate workers using `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1` with both configurations still pointing at `cuda:0`. Merge finished reader files via `scripts/merge_results.py`; it verifies checksums and rejects overlapping IDs. Save each completed stage or shard archive, file hashes, manifests, pilot lock, and resolved configs to persistent storage before releasing the worker.

For test, set `bundle="$vi/$dataset/test"`, select a new `run` directory, use the locked config and profile flags, and repeat the three staged arms. Score with `--pilot-lock "$vi/$dataset/pilot_lock.json"` and the matching `--track`. The evaluator requires all selected IDs in every arm, matched reader settings, and matching input and result checksums. Reports use proportions (multiply by 100 for percentage points). F1 and EM use NFC, Unicode casefold and punctuation removal, then whitespace tokenization. Add the frozen whole-answer mapping for references labeled `đúng` or `không`. Exact sentinel, translated or English refusal phrases, and formatting variants are counted separately from answer scoring.

VIMQA counts a release sentence as retained if the union of selected spans covers its non-whitespace characters. VixSTORY counts a passage as retained when at least one of its segments survives. The evaluator reports conditional passage retention only for questions with retrieved gold. It uses the Raw arm’s rendered context as the token denominator for every arm, including Full Gold Oracle. It reports macro retention and token-weighted retention, valid telemetry counts, stage latency, and mutually exclusive failure candidates. For long answers, partial lexical F1 and passage presence identify cases for review. They cannot establish that a reader made a factual or synthesis error.

The main endpoint is the raw normalized F1 difference for IterCOMP + stop versus Raw. It meets the predeclared threshold when its 10,000-resample paired lower confidence bound exceeds −2 F1 points at at most 50% pooled context retention. A confidence interval touching or crossing the margin is inconclusive at the retention target. Reports include Oracle versus baseline, exact McNemar tests for VIMQA EM, and sensitivity intervals over exact VIMQA gold-title sets and VixSTORY document prefixes. VixSTORY questions may belong to several document groups, so the bootstrap averages the sampled document weights within each question. Subgroup reports include denominators for both VIMQA answer types, labeled paragraph counts, and length bands, and for VixSTORY hop, linked passage count, scope, and Stage-1 evidence coverage.

## Blinded review and cross-benchmark report

VixSTORY selects 80 fixed test questions by hop and institution scope by default. Supply the same prediction files used for `score` to `evaluate_vi.py audit-export`. The output `blinded.jsonl` contains shuffled candidate answers and reference evidence. Hold `private_key.json` until ratings are complete. The reviewer fills `overall_correct` with a JSON boolean and scores institution attribution, numerical values or dates, and multi-part completeness with booleans or `null` for inapplicable criteria. Run `evaluate_vi.py audit-aggregate --key … --ratings … --output …` to summarize by arm, hop, and scope and estimate the paired difference in audited correctness.

Run `evaluate_vi.py compare-benchmarks --vimqa-report … --vixstory-report … --vixstory-audit … --output …` with the complete Track 1 reports for the primary comparison. Add `--mode diagnostic` for a Vietnamese adaptation, a Qwen ablation, or the preregistered VixSTORY priority slice. Diagnostic output records the track, subset, and official split size for each dataset. Both modes summarize within-dataset F1 changes, oracle recovery, context retention, LLM token ratios, stall behavior, and hop and failure diagnostics alongside the locked MuSiQue-Ans reference. The VIMQA two-labeled-paragraph stratum is an evidence-count proxy. The English aggregate anchor leaves unavailable paired intervals and failure buckets empty.
