# Vietnamese Diacritic Restoration: From Statistical N-Grams to Compact Hybrid Neural Rescoring

**Date**: 2026-12-22
**Repository revision baseline**: `033bc40` + uncommitted `v0.4.0` trigram/case refinements (`release/pypi`)
**Primary artifacts**: [results/2026-12-21_opt6_opt8/](../../results/2026-12-21_opt6_opt8/) | [experiments/](../../experiments/)

---

## Abstract & TL;DR

We study Vietnamese diacritic restoration under strict token accuracy (`vndiacritics.eval.score`, `skipped == 0`) across four evaluation suites: `dev`, `test`, `external`, and `nrl-ai/vn-diacritic-eval`. Starting from a zero-GPU register-balanced statistical baseline (`93.96%` `nrl`, `94.39%` `external`), we systematically isolate decoding bottlenecks, decontamination, neural bidirectional tagging (`TaggerV2`), directional accented language models (`AccentedLM-L2R/R2L`), quantization, and memory-mapped indexing.

- **Highest accuracy (Stage 3, 5 models, `667 MB` fp16):** **`98.71%` `dev`, `98.76%` `test`, `97.65%` `external`, `97.16%` `nrl`** — exceeding `>= 97.00%` on every gold suite.
- **Most balanced compact hybrid (`8a-Compact`, `W4A16` neural + `v4_bi_only`):** **`69.8 MB` neural** (`~165 MB` total disk), **`194 MB` peak VRAM**, **`97.10%` `nrl`**, **`97.45%` `external`**.
- **Fastest local real-time (`Option 6+`, Exp A + Exp B):** **`83 MB` fp16**, **`7.74 ms p50` / `14.88 ms p95`** (`b=1` Apple M3 MPS), **`96.95%` `nrl`** (9 tokens short of `97.00%`), with compact `mmap` unigram loading cutting RAM **30.8×** (`1,095 MB -> 35.6 MB`) and cold-load **574×** (`6.66 s -> 11.6 ms`).

---

## 1. Problem Formulation & Evaluation Protocol

Given an unaccented Vietnamese string `x` with preserved whitespace and letter case, restoration outputs `y` of equal token count carrying diacritics. All headline scores use **strict token accuracy**: exact case-insensitive match per whitespace-delimited token with `skipped == 0`.

### 1.1 Evaluation Suites

| Suite | Source & Split | Sentences | Tokens | Role |
| :--- | :--- | ---: | ---: | :--- |
| `dev` | `vndiacritics-holdout v1.1` (Wiki, Legal, OpenSubtitles; doc-level 2%) | 3,000 | 55,399 | Development check (pure-Python era) |
| `test` | `vndiacritics-holdout v1.1` (doc-level 2%, disjoint from `dev`/train) | 3,000 | 54,661 | Held-out report only, never tuned |
| `external` | Tatoeba (`1,500`) + UD_Vietnamese-VTB (`1,500`) | 3,000 | 41,669 | Unseen-source shift evaluation |
| `nrl` | `nrl-ai/vn-diacritic-eval` (`formal_72`, `business_55`, `conv_300`, `literary_800`) | 1,227 | 19,534 | Public SOTA benchmark grid |
| `ext-tune` | `external` minus 393 sentences overlapping `nrl` | 2,607 | 35,646 | **Sole tuning set** for Stage 1–3 & Option 6+/8a |

### 1.2 Anti-Leakage & Decontamination Protocol

- **Statistical corpus (`v2` shipped / `v4` research):** Document-level split via `blake2b(source:doc_id) mod 100` (`0–1` test, `2–3` dev, `4–99` train) in [scripts/split_docs.py](../../scripts/split_docs.py). Exact sentences appearing in `train` are dropped from `dev`/`test`/`external`.
- **Neural corpus (`lm_data`, `8.50M` sentences):** Built by [experiments/neural/prep_lm_data.py](../../experiments/neural/prep_lm_data.py) using punctuation-invariant vocabulary `lm_vocab.json` (`32,768` tokens; `500/500` invariance; `ext-tune` alpha UNK rate `0.4075%`). Excluded `9,828` exact sentence keys and `94,964` 8-word runs across **all four** eval sets via `excl_all.npz` (`eval_drop=433,138`, `dup_drop=416,743`).
- **Source mix (`lm_data`):** `web` (FineWeb-2 `vie_Latn`) `3,600,000` (42.3%), `voa` `1,980,817` (23.3%), `subtitles` `1,500,000` (17.6%), `legal` `1,000,000` (11.8%), `wiki` `421,776` (5.0%). Total kept: `8,492,593` train (`236.8M` tokens) + `10,000` val (`278.8K` tokens).
- **Holdout tuning rule:** `nrl`, `dev`, and `test` were graded one-shot only after hyperparameters and linear combination weights were locked on `ext-tune` via smooth expected-accuracy Adam + coordinate polish with 5-fold sentence cross-validation.

---

## 2. System Evolution & Unified Results

| Era / System | Neural Disk (fp16/quant) | `dev` | `test` | `external` | `nrl` | `ext-tune` | Source / Command |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Era 1–2:** `v2` bigram only (`K=10`) | 0 MB | 95.90%\* | 95.80%\* | 92.52%\* | 92.78%\* | 92.89%\* | `fill_matrix.py` (`v4` bi) |
| **Era 2:** `v2` trigram + case (shipped `v0.4.0`) | 0 MB | 97.55% | 97.44% | 94.39% | 93.96% | 94.83% | `bench/holdout_eval.py` |
| **Era 3 — Stage 0:** `v4` trigram + case (`K=10`) | 0 MB | 97.49% | 97.43% | 94.50% | 94.30% | 94.86% | `fill_matrix.py` |
| **Era 3 — Stage 1:** `v4 + big_final` + decode fixes | ~115 MB | 98.31% | 98.36% | 96.50% | 96.11% | 96.80% | `eval_v2.py` |
| **Era 3 — Option 5:** `TaggerV2` greedy | 83.0 MB | 98.28% | 98.41% | 96.99% | 96.52% | 97.25% | `fill_matrix.py` |
| **Era 3 — Opt 6 orig:** `TaggerV2 + v4` (`B=32`) | 83.0 MB | 98.52% | 98.63% | 97.20% | 96.90% | 97.42% | `opt6_expA.json` |
| **Era 3 — Opt 6+ (Exp A):** `T=1.8, lam=5, B=16, τ=5` | 83.0 MB | 98.54% | 98.65% | 97.21% | 96.95% | 97.42% | `opt6_expA.json` |
| **Era 3 — Stage 2:** 4 streams (`B=32`) | ~461 MB | 98.64% | 98.67% | 97.42% | 96.93% | 97.69% | `rescore.py` |
| **Era 3 — Opt 8a-Compact:** `W4A16 + bi_only, B=16, τ=5` | **69.8 MB** | 98.61% | 98.64% | 97.45% | **97.10%** | 97.65% | `phase2_results.json` |
| **Era 3 — Opt 8a-Balanced:** `W8A16 + bi_only, B=16, τ=5` | 130.2 MB | 98.63% | 98.68% | 97.52% | **97.07%** | 97.75% | `phase2_results.json` |
| **Era 3 — Opt 8a-Fast:** `fp16 + v4_full, B=8, τ=5` | 255.4 MB | 98.70% | **98.77%** | 97.55% | **97.14%** | 97.78% | `phase2_results.json` |
| **Era 3 — Opt 8a orig:** `fp16 + v4_full, B=16` | 251.0 MB | **98.72%** | 98.75% | 97.56% | **97.18%** | 97.77% | `fill_matrix.py` |
| **Era 3 — Stage 3:** 5 models (`B=64`) | 667.0 MB | 98.71% | 98.76% | **97.65%** | **97.16%** | **97.88%** | `rescore.py` |

*\*Bigram row measured on `v4` `bi.trie` with trigram disabled (`fill_matrix.py`).*

### 2.1 Comparison vs Public Models on `nrl-ai/vn-diacritic-eval`

Public model figures are quoted from the `nrl-ai/vn-diacritic-vit5-base` model card (word accuracy after NFC/punctuation normalization, GPU). `vndiacritics` figures use strict token accuracy (`skipped == 0`).

| System | Params | `formal_72` | `business_55` | `conv_300` | `literary_800` | Overall `nrl` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nrl-ai/vn-diacritic-small` | 115 M | 91.51% | 94.44% | 90.68% | 86.33% | — |
| `Toshiiiii1/..._5th` | 200 M | 98.14% | 97.81% | 93.94% | 89.40% | — |
| `nrl-ai/vn-diacritic-vit5-base` | 220 M | 99.52% | 96.14% | 94.16% | 89.97% | — |
| `vndiacritics` (`v0.4.0` trigram, CPU) | 0 (tables) | 98.95% | 97.68% | 95.64% | 92.65% | 93.96% |
| **Stage 3 (5 models, `B=64`, T4)** | 350 M | **99.71%** | **98.84%** | **97.64%** | **96.58%** | **97.16%** |

---

## 3. Key Ablation Findings

### 3.1 Stage 1 Zero-Training Decoding Fixes (`ext-tune`)
Three root causes drove errors in the initial `big_final.pt + v4` integration:
1. `max_candidates=10` dropped 82 gold tokens vs 27 at `K=16` (fixed with union pool `cap=20`).
2. Missing tagger emissions scored `0.0` instead of a negative penalty (`oov=-15.0`).
3. Standalone punctuation tokens (`12.5%` of `nrl` `literary_800`) were encoded as `<num>`, breaking Viterbi chains (fixed with punctuation-transparent tagger encoding and Viterbi mode `B`).

Combined gain on `ext-tune`: `96.67% -> 96.80%` (`-46` errors, `1,186 -> 1,140`).

### 3.2 Stage 2–3 Model Scaling (`ext-tune`, `B=64`)
- `TaggerV2` (`d512 L8`, `43.50M`, `83 MB`, 5 segments) reached **`97.25%` greedy**, outperforming `big_final.pt` (`96.26%`) and partially trained `TaggerV2-Big` (`d768 L12`, 3 segments, `96.36%`).
- Incremental 5-fold CV progression on `ext-tune`: `taggers+ng` **`97.38%`** (935 err) -> `+ lm_l2r` **`97.69%`** (823 err) -> `+ lm_r2l` **`97.78%`** (792 err) -> `+ lm_big` **`97.80%`** (785 err).
- `lm_big` (`210 MB`, ~39% of Stage 3 T4 latency) added only **`+0.02 pp` 5-fold CV** over `TaggerV2 + L2R + R2L`, justifying Option 8a as the Pareto base.

### 3.3 Option 6+ Upgrades (No LM)

| Experiment | Mechanism | Result vs Opt 6 Base (`nrl 96.90%`) | Verdict |
| :--- | :--- | :--- | :--- |
| **Exp A** (`exp_opt6_zero.py`) | Align beam pruning `lam=5.0` & emission temp `T=1.8` (`B=16, τ=5.0`) | **`+0.05 pp` `nrl` (`96.95%`, 595 err)**, identical to `B=32/64`, `0 ms` overhead | **Adopt** |
| **Exp A `bi_only`** | Drop `tri.trie` + `case.trie` without LM | `-0.14 pp` `nrl` (`96.81%`) | Reject (keep `tri.trie`) |
| **Exp B** (`bench_opt6_mmap_m3.py`) | Replace `uni.tsv` + Python dicts with `marisa_trie` + `mmap` CSR (`min_count=2`) | **574× faster load** (`6.66 s -> 11.6 ms`), **30.8× less RAM** (`1,095 -> 35.6 MB`), **2.0× smaller disk** (`47.6 -> 23.4 MB`) | **Adopt** |
| **Exp C / C2** (`train_tv2_refine.py`) | 2-pass masked refinement (`+0.06 MB` zero-init `refine_proj`) | Standalone (`no v4`): **`+0.08 pp` `nrl` (`96.60%`)**, `external` **`97.00%`**; with `v4`: `96.91–96.93%` (`-0.02 to -0.04 pp` vs Exp A) | Adopt for zero-`v4` mode only |

### 3.4 Option 8a-Lite (No Retraining)
- **Precision + chunked CE (`s1_results.json`):** Fixing `fp32` upcast and chunking the `[B, T, 32768]` cross-entropy cut peak VRAM **3.5×** (`1,235.6 -> 350.2 MB`), static VRAM **47%** (`507.3 -> 267.3 MB`), and `b=64` latency **34%** (`24.40 -> 16.10 ms/s`).
- **Token-locking gating (`margin_tau`):** Locking words with `log p1 - log p2 > τ` skipped beam+LMs on `20–43%` of sentences. `B=16, τ=6.0` matched/beat `τ=∞` (`97.78%` vs `97.77%` on `ext-tune`) at `7.03 ms/s` (`2.24×` faster); `B=8, τ=5.0` hit `3.74 ms/s` (`4.2×` faster).
- **`v4` table ablation (`s2_results.json`, `phase2_results.json`):** Dropping `tri.trie` + `case.trie` (`v4_bi_only`, `95 MB`) saved `174 MB` disk while keeping `nrl >= 97.07%` when paired with `L2R+R2L`. Removing `v4` entirely (`8a-NoV4`, `130.2 MB` total) reached `96.99%` `nrl` (`-0.01 pp`).
- **GPU quantization (`s3_results.json`):** `W8A16` per-channel (`130.2 MB`) was **lossless** (`97.77%` vs `97.77%`). `W4A16_full` group-128 (`69.8 MB`) lost only `-0.017 pp` at `B=16` (`97.75%`), cutting neural disk **3.6×**.

---

## 4. Error Analysis, Threats to Validity & Licensing

- **Residual errors:** On `Stage 3`, `external` retains `978` errors (Tatoeba `138`, UD-VTB `840`); `nrl` retains `555` errors (`literary_800` `474` = `85.4%` of all `nrl` errors). Mid-sentence capitalized person names colliding with common words (`Thanh`/`thành`, `Tom`/`tôm`) dominate cross-source error mass.
- **External/nrl overlap:** `external` and `nrl` share `393` sentences (`24` Tatoeba, `369` UD-VTB). Tuning always used `ext-tune` (`external` minus those `393`).
- **Evaluation variance:** Latency runs reflect single-machine measurements on Colab T4, Colab 2-vCPU, and Apple M3 (16 GB). `nrl` `S4` CPU ONNX timing used an `n=150` conversational-heavy slice (noted separately in the efficiency report).
- **Licensing:** The shipped pure-Python `v2` corpus excludes all restricted sources (`CORPORA.md`). The research-only `v4` / `lm_data` corpus adds **FineWeb-2 (`vie_Latn`)**, which requires **ODC-By 1.0 attribution** and compliance with **Common Crawl Terms of Use**; no corpus text or model weights are redistributed in git or PyPI wheels.

---

## 5. Reproducibility Appendix

| Artifact / Result | Path / Command |
| :--- | :--- |
| Locked Stage 3 weights (9) | `1.771,0.250,1.151,1.161,1.433,1.093,0.717,0.466,1.179` (`tv2, tv2_big, ng, l2r_t, l2r_c, r2l_t, r2l_c, big_t, big_c`) |
| Locked Option 8a weights (6) | `v4_full`: `1.198,0.916,1.263,1.768,0.856,1.144` · `v4_bi_only`: `1.651,0.141,1.547,1.696,1.212,0.876` |
| Neural checkpoints (`fp16`) | `.tmp/neural/lm/{tagger_v2,tv2_big,lm_l2r,lm_r2l,lm_big}_best.pt` (+ `.pt.json`) |
| Canonical JSON snapshots | `results/2026-12-21_opt6_opt8/{s1,s2,s3,s4,phase2,local_m3_opt6,opt6_expA,exp_opt6_mmap_m3,opt6_refine_eval,opt6_refine_frozen_eval}.json` |
| Detailed companion reports | [Option 8a Lite](2026-12-21-option8-lightweight-benchmark.md) · [Option 6+](2026-12-21-option6-plus-benchmark.md) · [Deployment & Efficiency](2026-12-22-deployment-and-efficiency-analysis.md) |
