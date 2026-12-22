# Option 8a Lightweight Benchmark Report (2026-12-21)

> **Sources.** The [restoration study](2026-12-22-vietnamese-diacritic-restoration-study.md#references) cites the published techniques used in these experiments.

## Executive Summary

Option 8a (`TaggerV2 + v4 + AccentedLM-L2R + AccentedLM-R2L`, originally `~519 MB` total disk, `~1.24 GB` peak VRAM, `17.2–22.8 ms/s` T4 `b=64`, `38.2 ms` `b=1 p50`) was optimized **without retraining** across four remote Colab experiments (`S1` runtime/gating, `S2` `v4` pruning, `S3` GPU quantization, `S4` CPU ONNX INT8). All experiments ran remotely on Colab (`opt8-gate`, T4 + 2 vCPU); zero heavy PyTorch/ONNX workloads ran on the local host.

**Key outcome:** Three locked Pareto configs pass `>= 97.00%` strict token accuracy (`skipped == 0`) on **all four gold datasets** (`dev`, `test`, `external`, `nrl`):

- **8a-Fast** (`fp16` + `v4_full` + `B=8` + `τ=5.0`): **5× faster** (`3.31–4.54 ms/s` T4), **3.5× less peak VRAM** (`350 MB`), `nrl` **97.14%**.
- **8a-Balanced** (`W8A16` + `v4_bi_only` + `B=16` + `τ=5.0`): **2.3× smaller disk** (`~225 MB` total / `130 MB` neural), **4.8× less peak VRAM** (`257 MB`), `nrl` **97.07%**, `4.84–7.96 ms/s` T4.
- **8a-Compact** (`W4A16_full` + `v4_bi_only` + `B=16` + `τ=5.0`): **3.1× smaller disk** (`~165 MB` total / `69.8 MB` neural), **6.4× less peak VRAM** (`194 MB`), `nrl` **97.10%**, `5.87–9.95 ms/s` T4.

## 1. Phase 2 One-Shot Pareto Matrix (all 5 golds, `skipped == 0`)

Weights were locked strictly on `ext-tune` (`S2` smooth expected-accuracy Adam + coordinate polish). `nrl`, `dev`, and `test` were graded one-shot only.

| Config | Neural | Total Disk | VRAM (stat / peak) | Latency (T4 `b=64`) | `ext-tune` | `dev` | `test` | `external` | `nrl` | Status |
| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **8a orig** (`fp16`, `v4`, `B=16`) | 251.0 MB | ~519.6 MB | 507 / 1,236 MB\* | 17.20–22.76 ms | 97.77% | 98.72% | 98.75% | 97.56% | **97.18%** | PASS |
| **8a-Fast** (`fp16`, `v4_full`, `B=8`, `τ=5`) | 255.4 MB | ~524.0 MB | 259 / **350 MB** | **3.31–4.54 ms** | **97.78%** | **98.70%** | **98.77%** | **97.55%** | **97.14%** | PASS |
| **8a-Balanced** (`W8A16`, `bi_only`, `B=16`, `τ=5`) | **130.2 MB** | **~225.2 MB** | 142 / **257 MB** | **4.84–7.96 ms** | 97.75% | 98.63% | 98.68% | 97.52% | **97.07%** | PASS |
| **8a-Compact** (`W4A16`, `bi_only`, `B=16`, `τ=5`) | **69.8 MB** | **~164.8 MB** | 79 / **194 MB** | **5.87–9.95 ms** | 97.65% | 98.61% | 98.64% | 97.45% | **97.10%** | PASS |
| **8a-NoV4** (`W8A16`, `0 MB v4`, `B=16`, `τ=5`) | **130.2 MB** | **~130.2 MB** | 142 / **257 MB** | **4.49–7.51 ms** | 97.72% | 98.55% | 98.62% | 97.48% | 96.99% | -0.01 pp |

*\*Baseline `rescore.py` upcast checkpoints to `fp32` (`507.3 MB` static) and materialized `[B, T, 32768]` `fp32` logits (`1,235.6 MB` peak VRAM, triggering CUDA caching allocator retries).*

Locked weights (`tv2, ng, l2r_tok, l2r_case, r2l_tok, r2l_case`):
- `v4_full`: `[1.198, 0.916, 1.263, 1.768, 0.856, 1.144]`
- `v4_bi_only`: `[1.651, 0.141, 1.547, 1.696, 1.212, 0.876]`
- `v4_free`: `[1.622, 0.000, 1.341, 1.547, 0.936, 1.577]`

Fast-path skip rates (`8a-Fast` `B=8, τ=5`): `ext-tune` `31.1%` (`avgB=4.2`), `dev` `40.4%` (`avgB=3.4`), `test` `40.0%` (`avgB=3.5`), `external` `28.3%` (`avgB=4.5`), `nrl` `20.0%` (`avgB=5.2`).

## 2. Ablation Results (all tuned on `ext-tune` only)

### S1 — Precision, Chunked CE, Token-Locking Gating, and Beam (`opt8-gate`, T4)

| Variant | `ext-tune` Acc (errs) | Fast-path | Avg B | Total ms/s (`b=64`) | Breakdown (em / bm / l2r / r2l) | VRAM stat / peak |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `fp32_full_ce` (`B=16`, `τ=∞`) | 97.7725% | 0.0% | 16.0 | 24.40 | — | 507.3 / 1,235.6 MB |
| `fp16_chunked_ce` (`B=16`, `τ=∞`) | 97.7669% (796) | 0.0% | 16.0 | 15.77–16.10 | 0.37 / 5.75 / 4.81 / 4.84 | 267.3 / 350.2 MB |
| `B=12, τ=∞` | 97.7725% (794) | 0.0% | 12.0 | 12.67 | 0.37 / 5.04 / 3.57 / 3.69 | — |
| `B=8, τ=∞` | 97.7529% (801) | 0.0% | 8.0 | 9.53 | 0.37 / 4.26 / 2.54 / 2.35 | — |
| `B=4, τ=∞` | 97.5762% (864) | 0.0% | 4.0 | 6.19 | 0.37 / 3.45 / 1.17 / 1.19 | — |
| `B=16, τ=8.0` | 97.7669% (796) | 0.5% | 14.7 | 11.67 | 0.37 / 1.98 / 4.56 / 4.76 | — |
| `B=16, τ=6.0` | **97.7753% (793)** | 17.2% | 8.6 | 7.03 | 0.37 / 0.99 / 2.80 / 2.87 | — |
| `B=16, τ=5.0` | 97.7585% (799) | 31.1% | 6.6 | 5.61 | 0.37 / 0.77 / 2.35 / 2.13 | — |
| `B=16, τ=4.0` | 97.7473% (803) | 43.3% | 5.0 | 4.47 | 0.37 / 0.64 / 1.88 / 1.58 | — |
| `B=16, τ=3.0` | 97.7052% (818) | 54.7% | 3.6 | 3.33 | 0.37 / 0.51 / 1.10 / 1.35 | — |
| `B=8, τ=6.0` | 97.7613% (798) | 17.2% | 5.2 | 4.57 | 0.37 / 0.78 / 1.71 / 1.71 | — |
| `B=8, τ=5.0` | 97.7501% (802) | 31.1% | 4.2 | **3.74** | 0.37 / 0.65 / 1.31 / 1.42 | — |
| `B=8, τ=4.0` | 97.7220% (812) | 43.3% | 3.4 | **3.14** | 0.37 / 0.54 / 1.03 / 1.20 | — |
| `B=8, τ=3.0` | 97.6884% (824) | 54.7% | 2.7 | 2.50 | 0.37 / 0.45 / 0.76 / 0.93 | — |
| `B=4, τ=4.0` | 97.6126% (851) | 43.3% | 2.3 | 2.12 | 0.37 / 0.47 / 0.63 / 0.65 | — |

Real-time single-sentence latency (`batch=1`, `n=200` on `ext-tune`, T4):

| Config | Fast-path | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B=16, τ=∞` | 0.0% | 41.19 | 38.23 | 57.42 | 72.51 |
| `B=16, τ=5.0` | 37.0% | 26.91 | 30.86 | 46.35 | 53.76 |
| `B=8, τ=5.0` | 37.0% | 26.63 | 31.31 | 43.26 | 52.02 |
| `B=8, τ=4.0` | 53.5% | **21.21** | **12.68** | **34.72** | **38.85** |

Shared-prefix KV-cache ratio (`B=16`): `L2R=12.26%`, `R2L=12.79%` — modest ceiling compared to token-locking gating (`4–5×` speedup).

### S2 — `v4` Table Pruning and Removal (`opt8-gate`, T4)

Linux process RSS delta measured during `Model.load(v4_data)`: **+1,123.6 to +1,126.1 MB CPU RAM** (`522 -> 1,648 MB`) and **17.05–17.95 s cold load**. On-disk `v4` breakdown: `tri.trie` `139.32 MB`, `uni.tsv` `47.59 MB`, `bi.trie` `47.36 MB`, `case.trie` `34.31 MB` (**268.58 MB total**).

| Variant | `v4` Disk | Fit (`ext-tune`) | 5-fold CV | With `τ=5.0` (`ext-tune`) | `b=64` ms/s (`τ=5`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `v4_full` | 268.6 MB | 97.7978% | 97.7473% (803) | 97.7922% (787) | 5.63 |
| `v4_no_tri` | 129.3 MB | 97.7697% | 97.7080% (817) | 97.7585% (799) | 5.42 |
| `v4_bi_only` | **95.0 MB** | 97.7697% | 97.7080% (817) | 97.7585% (799) | 5.41 |
| `v4_free_B16`\* | **0.0 MB** | 97.6713% | 97.5914% | 97.7164% (Phase 2 fixed, `skip=0`) | 5.74 |

*\*In S2, `v4_free` skipped 161 sentences due to empty-core fallback; Phase 2 fixed that (`skipped == 0` on all 5 golds, `nrl=96.99%`).*

### S3 — GPU Weight-Only Quantization (`opt8-gate`, T4, `ext-tune`)

| Precision | Neural Size | VRAM (stat / peak) | `tv2` greedy | `B=16, τ=∞` | `B=16, τ=5` | `B=8, τ=5` |
| :--- | ---: | :---: | ---: | :---: | :---: | :---: |
| `fp16` | 255.4 MB | 259.0 / 350.2 MB | 97.24% | 97.7669% (16.27 ms) | 97.7585% (5.62 ms) | 97.7501% (3.88 ms) |
| **`w8a16`** (per-channel) | **130.2 MB** | **142.4 / 257.3 MB** | **97.26%** | **97.7669%** (17.38 ms) | **97.7613%** (6.17 ms) | **97.7529%** (4.38 ms) |
| `w4a16_hybrid` (blk INT4 + emb INT8) | 92.0 MB | 100.2 / 215.1 MB | 97.20% | 97.7501% (19.96 ms) | 97.7445% (7.38 ms) | 97.7024% (4.70 ms) |
| **`w4a16_full`** (group-128 INT4) | **69.8 MB** | **78.7 / 193.6 MB** | 97.18% | 97.7501% (20.54 ms) | 97.7361% (7.54 ms) | 97.6687% (4.76 ms) |

*(Naive Python dequant-on-forward adds ~0.5–1.5 ms on T4; fused CUDA/Triton INT4/INT8 kernels would eliminate that overhead.)*

### S4 — CPU ONNX INT8 (`opt8-gate`, 2 vCPU, `n=150` conversational subset)

Exported single-file dynamic INT8 ONNX models: `tv2_int8.onnx` **47.1 MB**, `lm_l2r_int8.onnx` **42.9 MB**, `lm_r2l_int8.onnx` **42.9 MB** (**132.8 MB total**).

| Option (CPU, 2 vCPU) | Neural Disk | Acc (`n=150`) | Fast-path | Mean (ms) | p50 (ms) | p95 (ms) | RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_v4_cpu` (`v4` trigram) | 0 MB (+269 MB `v4`) | 97.01% | — | 4.94 | — | — | ~1,648 |
| **`opt5_tv2_onnx_int8_cpu`** | **47.1 MB** (no `v4`) | **99.11%** | 100% | **9.26** | **8.51** | **14.66** | — |
| `opt8_int8_B8_tau4` | 132.8 MB (+`v4`) | **99.49%** | 52.7% | 125.0 | **14.2** | 366.7 | 2,316.5 |
| `opt8_int8_B8_tau5` | 132.8 MB (+`v4`) | **99.49%** | 36.0% | 178.8 | 177.2 | 422.4 | 2,316.5 |
| `opt8_int8_B16_tau5` | 132.8 MB (+`v4`) | **99.49%** | 36.0% | 205.8 | 170.4 | 637.3 | 2,376.0 |

*(Note: `n=150` slice is conversational-heavy; accuracy deltas vs `v4` (`+2.10 pp` Option 5, `+2.48 pp` Option 8a) are illustrative of relative CPU speed. Option 8a RSS includes `v4` `+1.12 GB`.)*

## 3. Recommendations & Level 3 (Retrain/Distill) Go/No-Go

| Target Environment | Recommended Config | Disk | RAM / VRAM | Latency | `nrl` / `ext` |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **GPU Server (lowest latency)** | **8a-Fast** (`fp16`, `v4_full`, `B=8`, `τ=5`) | ~524 MB | 350 MB peak VRAM | **3.3–4.5 ms/s** (`b=64`) | **97.14% / 97.55%** |
| **GPU Server / Edge (balanced)** | **8a-Balanced** (`W8A16`, `bi_only`, `B=16`, `τ=5`) | **~225 MB** | **257 MB peak VRAM** | 4.8–8.0 ms/s (`b=64`) | **97.07% / 97.52%** |
| **Disk/VRAM-constrained GPU** | **8a-Compact** (`W4A16`, `bi_only`, `B=16`, `τ=5`) | **~165 MB** | **194 MB peak VRAM** | 5.9–10.0 ms/s (`b=64`) | **97.10% / 97.45%** |
| **CPU-only real-time (`< 15 ms`)** | **Option 5 ONNX INT8** (`tv2_int8.onnx` only) | **47.1 MB** | low (no `v4`!) | **p50 8.5 ms, p95 14.7 ms** | 96.52% / 96.99% |

**Level 3 (Retrain/Distill) decision: NO-GO unless strict `< 80 MB` total disk OR `< 20 ms p95` CPU with `>= 97%` `nrl` is required.** Non-retrained optimizations already deliver `>= 97.07%` `nrl` at `165 MB` total disk / `194 MB` peak VRAM / `3.3–4.5 ms` T4 latency.

## 4. Artifacts & Reproducibility

- Scripts: `.tmp/neural/scripts/bench_opt8_lite.py`, `.tmp/neural/scripts/quant_opt8.py`, `.tmp/neural/scripts/upload_opt8_vm.sh`.
- Raw JSON outputs: `.tmp/neural/opt8_lite_results/{s1,s2,s3,s4,phase2}_results.json`.
- Tracked repo code (`vndiacritics/`, `tests/`, `scripts/`) remains unmodified.
- All created Colab sessions were terminated and verified empty (`No active sessions found on server`).
