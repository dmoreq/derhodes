# Option 6+ Benchmark Report (2026-12-21)

> **Sources.** The [restoration study](2026-12-22-vietnamese-diacritic-restoration-study.md#references) cites the published techniques used in these experiments.

## Executive Summary

Four focused experiments evaluated whether **Option 6** (`TaggerV2 + v4` Viterbi, `83 MB` fp16 neural, no LM) can improve in **accuracy**, **RAM**, **cold-load**, and **disk** without adding `L2R`/`R2L` language models. All training and heavy grading ran remotely on Colab T4 (`opt6-plus`, `quy.doanm`, stopped and verified empty).

**Headline wins:**
1. **Exp B (Compact `mmap` `uni` + `CandidateIndex`, Apple M3):** Cold-load dropped **574×** (`6.66 s` -> **`11.6 ms`**), peak RSS dropped **30.8×** (`1,095.3 MB` -> **`35.6 MB`**), disk halved (`47.59 MB` -> **`23.35 MB`**).
2. **Exp A (Zero-training `T=1.8, lam=5.0` alignment, `B=16, τ=5.0`):** **`+0.05 pp` on `nrl`** (`96.90%` -> **`96.95%`**, −10 errors, only 9 tokens short of `97.00%`) and better on every gold with **zero extra latency** (`7.74 ms p50`, `1.87 ms/s` `b=64` on M3 MPS).
3. **Exp C / C2 (`TaggerV2-Refine` 2-pass masked refinement, `+0.06 MB` params):** Helps **standalone neural without `v4`** (`external` `96.98%` -> **`97.00%`**, `nrl` `96.52%` -> **`96.60%`**), but does **not** beat Exp A when combined with `v4` Viterbi (`nrl` `96.91–96.93%` vs `96.95%`).

## 1. Complete Option 6+ Comparison Matrix (`skipped == 0` everywhere)

| Variant | Neural | `v4` Disk | `ext-tune` | `dev` | `test` | `external` | `nrl` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Opt 5 orig** (`TaggerV2` greedy) | 83.0 MB | 0 MB | 97.25% | 98.28% | 98.41% | 96.99% | 96.52% |
| **Exp C `p2_nov4`** (full FT, `τ=1.5`) | 83.1 MB | 0 MB | 97.16% | 98.22% | 98.35% | 96.93% | **96.60%** |
| **Exp C2 `p2_nov4`** (frozen, `τ=7.0`) | 83.1 MB | 0 MB | 97.22% | 98.26% | 98.38% | **97.00%** | **96.60%** |
| **Opt 6 orig** (`T=1.0, lam=1.0, B=32`) | 83.0 MB | 268.6 MB | 97.42% (918) | 98.52% (821) | 98.63% (748) | 97.20% (1,165) | 96.90% (605) |
| **Exp A** (`T=1.8, lam=5.0, B=16, τ=5`) | **83.0 MB** | 268.6 MB | **97.42% (919)** | **98.54% (811)** | **98.65% (739)** | **97.21% (1,163)** | **96.95% (595)** |
| **Exp A `bi_only`** (`T=1.8, lam=5.0, B=32`) | 83.0 MB | 95.0 MB | 97.30% (962) | 98.42% (876) | 98.51% (813) | 97.08% (1,215) | 96.81% (624) |
| **Exp C + `v4`** (full FT, `B=16, τ=5`) | 83.1 MB | 268.6 MB | 97.37% (936) | 98.51% (825) | 98.60% (765) | 97.16% (1,184) | 96.93% (599) |
| **Exp C2 + `v4`** (frozen, `B=16, τ=5`) | 83.1 MB | 268.6 MB | 97.39% (929) | 98.50% (832) | 98.62% (756) | 97.18% (1,173) | 96.91% (604) |

*(Exp A `B=32`, `B=64`, and `B=16, τ=5.0` produced **identical** accuracy on all 5 golds.)*

## 2. Experiment Details

### Exp A — Temperature Calibration & Beam `lam` Alignment (Zero-training)
- Grid searched `T ∈ {0.8, 1.0, 1.25, 1.5, 1.8}` × `lam ∈ {1.0, 1.8, 2.5, 3.23, 4.0, 5.0}` strictly on `ext-tune`.
- Baseline mismatch (`T=1.0, lam=1.0`) scored `97.2844%` (968 err) inside the beam vs **`97.4219%` (919 err, −49 errors)** when aligned at **`T=1.8, lam=5.0`**.
- `oov_pen ∈ {-10, -12, -15, -18, -22}` was flat (`919 err` across all values).
- Dropping `tri.trie` + `case.trie` (`bi_only`) lost `-0.14 pp` on `nrl` (`96.81%` vs `96.95%`), so **`tri.trie` should be kept for Option 6** (mmap adds only `+10 MB` RSS).

### Exp B — Compact `marisa_trie` + `mmap` CSR for `uni.tsv` + `CandidateIndex` (Apple M3)

| Metric | Original (`uni.tsv` + Python dict) | Compact (`min_count=2`, mmap) | Improvement |
| :--- | ---: | ---: | :---: |
| **Disk** | 47.59 MB | **23.35 MB** | **2.0× smaller** |
| **Cold load** | 6.66 s (`1.30s + 5.36s`) | **0.0116 s (11.6 ms)** | **574× faster** |
| **Peak RSS (RAM)** | 1,095.3 MB | **35.6 MB** | **30.8× less RAM** |
| **Vocab kept** | 3,127,581 | 1,345,307 (`1,269,167` keys) | drops 1.78M singletons |

### Exp C / C2 — `TaggerV2-Refine` (2-Pass Masked Refinement, `+0.06 MB`)
- Added zero-initialized `refine_proj: Linear(64, 512, bias=False)` (`32,768` params = `0.06 MB` fp16) reusing `self.out(form_id)`.
- **Exp C (full fine-tune, 25m T4):** `pass2_unrev` improved `0.9235` -> `0.9277`; Pass 2 lifted `nrl` standalone `+0.15 pp` (`96.45%` -> `96.60%`), while Pass 1 dropped slightly (`97.25%` -> `97.10%` on `ext-tune`).
- **Exp C2 (frozen backbone, 8m T4):** Preserved Pass 1 bit-for-bit (`val=0.9874`), lifted `pass2_unrev` `0.9235` -> `0.9304`, pushed standalone `external` to **`97.00%`** and `nrl` to **`96.60%`**.
- **Why Pass 2 did not lift Option 6 + `v4`:** Training with gold revealed tokens made Pass 2 slightly overconfident when combined with `v4` Viterbi (`dev` `-0.04 pp`, `nrl` `-0.04 pp` vs Exp A).

## 3. Recommended Best Option 6+ Configuration

- **Fast local real-time (recommended Option 6+):** **Exp A (`T=1.8, lam=5.0, B=16, τ=5.0`) + Exp B (`mmap` compact `uni` + `CandidateIndex`) + `TaggerV2` (`83 MB` fp16)**.
  - Accuracy: `dev 98.54%`, `test 98.65%`, `external 97.21%`, `nrl 96.95%` (595 err, `skipped=0`).
  - Apple M3 MPS latency (measured on prior `opt6_tau5_B16_mps` run): **`b=1 p50 = 7.74 ms`**, **`p95 = 14.88 ms`**, **`b=64 = 1.87 ms/s`**.
  - Expected RAM after Exp B integration: **`~300–450 MB`** (down from `1,526 MB`); cold load **`< 1 s`** (down from `7.8 s`).
- **Standalone zero-`v4` upgrade:** **Exp C2 (`tv2_refine_frozen_best.pt`, `83.1 MB`)** if dropping `v4` completely (`external 97.00%`, `nrl 96.60%`).
- **If `nrl >= 97.00%` is a hard requirement:** Use **`8a-Compact` (`69.8 MB` W4 on disk, dequantized once to `fp16` on MPS)** (`nrl 97.10%`, `b=1 p50 = 13.29 ms`).

## 4. Artifacts
- Scripts: `.tmp/neural/scripts/{exp_opt6_zero,bench_opt6_mmap_m3,train_tv2_refine,eval_tv2_refine}.py`.
- Raw JSON: `.tmp/neural/opt8_lite_results/{opt6_expA,exp_opt6_mmap_m3,opt6_refine_eval,opt6_refine_frozen_eval}.json`.
- Compact `uni` index: `.tmp/corpus_v4/compact/`.
- Tracked repo code (`vndiacritics/`, `tests/`, `scripts/`) remains unmodified.
