# Deployment & Systems Efficiency Analysis (2026-12-22)

**Companion to**: [2026-12-22-vietnamese-diacritic-restoration-study.md](2026-12-22-vietnamese-diacritic-restoration-study.md)
**Raw JSON evidence**: [results/2026-12-21_opt6_opt8/](../../results/2026-12-21_opt6_opt8/)

---

## Executive Summary

We benchmark the Pareto frontier of latency, peak RAM/VRAM, cold-load time, and disk footprint across three hardware targets: **Colab NVIDIA T4**, **Colab 2-vCPU (ONNX INT8)**, and **Apple Silicon M3 (16 GB, MPS/CPU)**.

- **Biggest RAM/load win:** Replacing `uni.tsv` + Python `CandidateIndex` with `marisa_trie` + `mmap` CSR (`min_count=2`) cuts RAM **30.8×** (`1,095.3 -> 35.6 MB`) and cold-load **574×** (`6.66 s -> 11.6 ms`).
- **Biggest GPU latency/VRAM win:** Native `fp16` + chunked CE + token-locking gating (`τ=5.0`) accelerates Option 8a **5×** on T4 (`17.2–22.8 -> 3.31–4.54 ms/s`) and cuts peak VRAM **3.5×** (`1,235.6 -> 350.2 MB`).
- **Critical M3 MPS pitfall:** Unfused PyTorch INT4 `QuantLinear` is **3.9× slower** than native `fp16` at `b=1` on Apple M3 (`48.99 ms` vs `13.29 ms p50`). Store `W4A16` on disk (`69.8 MB`) and dequantize once to `fp16` at load time.

---

## 1. Hybrid Pipeline Architecture

```mermaid
flowchart LR
    In["Unaccented Text"] --> TV2["TaggerV2 (83 MB fp16 / 47 MB INT8)"]
    TV2 --> Gate{"Margin > tau?"}
    Gate -- "Yes (20-43%)" --> Out["Restored Text (Fast Path)"]
    Gate -- "No (ambiguous)" --> Beam["Token-Locked Beam (B=8..16, v4)"]
    Beam --> LM["AccentedLM L2R + R2L (optional)"]
    LM --> Out
```

---

## 2. Cross-Platform Pareto Matrix

| Configuration | Target Hardware | Neural Disk | Total Disk | Peak VRAM / RAM | `b=1` p50 / p95 | `b=64` ms/s | `nrl` Acc |
| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: |
| `v4` trigram + case | Colab CPU | 0 MB | 268.6 MB | ~1,648 MB RSS | — | 4.06–5.37 ms | 94.30% |
| **Opt 5** (`TaggerV2` ONNX INT8) | Colab 2 vCPU | **47.1 MB** | **47.1 MB** | low (no `v4`) | **8.51 / 14.66 ms** | — | 96.52%\* |
| **Opt 5** (`TaggerV2` `fp16`) | M3 MPS | 83.0 MB | 83.0 MB | low (no `v4`) | **4.79 / 8.64 ms** | — | 96.52% |
| **Opt 6+** (`T=1.8, lam=5, B=16, τ=5`) | M3 MPS | 83.0 MB | ~327 MB | ~350–450 MB\*\* | **7.74 / 14.88 ms** | **1.87 ms** | 96.95% |
| **Opt 6+** (`B=8, τ=5`) | M3 CPU (`fp32`) | 83.0 MB | ~327 MB | ~350–450 MB\*\* | 35.86 / 74.61 ms | 12.85 ms | 96.95% |
| **8a-Fast** (`fp16, v4_full, B=8, τ=5`) | Colab T4 | 255.4 MB | ~524 MB | 350 MB VRAM | — | **3.31–4.54 ms** | **97.14%** |
| **8a-Balanced** (`W8, bi_only, B=16, τ=5`) | Colab T4 | 130.2 MB | ~225 MB | 257 MB VRAM | — | 4.84–7.96 ms | **97.07%** |
| **8a-Compact** (`W4` naive, `bi_only`) | Colab T4 | **69.8 MB** | **~165 MB** | **194 MB VRAM** | — | 5.87–9.95 ms | **97.10%** |
| **8a-Compact** (`W4` naive, `bi_only`) | M3 MPS | **69.8 MB** | **~165 MB** | 1,564 MB RSS\*\*\* | 48.99 / 238.81 ms | 21.97 ms | **97.10%** |
| **8a-bi_only** (`fp16` native) | M3 MPS | 255.4 MB | ~350 MB | 1,564 MB RSS\*\*\* | **13.29 / 55.67 ms** | **17.61 ms** | **97.07%** |
| **8a-INT8** (`B=8, τ=4`, ONNX) | Colab 2 vCPU | 132.8 MB | ~401 MB | 2,316 MB RSS | 14.2 / 366.7 ms | — | ~97.1% |

*\*Full-gold accuracy from `fill_matrix.py`; `n=150` conversational slice measured `99.11%` vs `v4` `97.01%` (`s4_results.json`).*
*\*\*Projected RAM after replacing `uni.tsv` with Exp B compact `mmap` index (`1,095 -> 35.6 MB` delta).*
*\*\*\*Measured before Exp B `mmap` integration (`bench_local_8a_compact.py`).*

---

## 3. Root-Cause Resource Findings

### 3.1 GPU VRAM Spike (`1,236 MB -> 350 MB`)
Legacy `rescore.py` upcast `fp16` checkpoints to `fp32` (`507.3 MB` static) and materialized `[B, T, 32768]` `fp32` logits inside `score_sequences`, triggering CUDA caching allocator retries. Keeping native `fp16` weights and chunking cross-entropy over `256` rows eliminated every OOM warning with `-0.006 pp` delta (`s1_results.json`).

### 3.2 CPU RAM Bloat (`1,095 MB -> 35.6 MB`)
`Model.load()` parsed `uni.tsv` (`47.6 MB` text, `3.13M` types) into a Python `dict` (`463.6 MB` RSS, `1.30 s`) and built `CandidateIndex` (`+631.7 MB` RSS, `5.36 s`). Packing `count >= 2` (`1.35M` types) into `marisa_trie` + memory-mapped CSR `numpy` arrays (`exp_opt6_mmap_m3.json`) reduced disk to `23.35 MB`, cold-load to **`11.6 ms`**, and RSS to **`35.6 MB`**.

### 3.3 Shared-Prefix Ceiling vs Token-Locking Gating
At `B=16`, beam hypotheses share only **`12.26%` (L2R) / `12.79%` (R2L)** of prefix tokens (`s1_results.json`), capping KV-cache prefix sharing gains. Token-level confidence locking (`margin_tau = 5.0`) delivered **`4–5×` end-to-end speedup** instead by shrinking beam branching and skipping LM calls on `20–43%` of sentences.

### 3.4 Unfused INT4 Penalty on Apple Silicon MPS
Measured directly on Apple M3 (16 GB, `torch 2.16.0`, `n=100` `b=1`, `n=150` `b=64`):

| Stage | `W4A16` naive (`b=1`) | `fp16` native (`b=1`) | `W4A16` naive (`b=64`) | `fp16` native (`b=64`) |
| :--- | ---: | ---: | ---: | ---: |
| `TaggerV2` | 28.88 ms | **3.60 ms** | 1.69 ms | 1.32 ms |
| Beam (`v4_bi_only`) | 0.64 ms | 0.44 ms | 0.37 ms | 0.37 ms |
| `L2R + R2L` | 46.42 ms | **15.19 ms** | 19.91 ms | 15.92 ms |
| **Total mean** | **75.93 ms** | **19.24 ms** | **21.97 ms** | **17.61 ms** |

Because Metal executes unfused bit-unpack operations on every linear/embedding call, `W4A16` should be used as an **on-disk distribution format (`69.8 MB`)** and dequantized once to `fp16` at load time (`+185 MB` RAM) unless fused MLX/Metal INT4 kernels are added.

---

## 4. Deployment Recommendations & Level-3 Decision

| Deployment Scenario | Recommended Stack | Why |
| :--- | :--- | :--- |
| **Zero-dependency Python library** | `vndiacritics v0.4.0` (`v2` trigram + case) | Pure Python (`marisa-trie` only), ~500–700 sent/s CPU, `97.44%` `test` |
| **Apple Silicon local app (fastest)** | **Option 6+ (Exp A + Exp B)** | **`7.74 ms p50`**, `1.87 ms/s` `b=64`, `96.95%` `nrl` |
| **Compact `>= 97%` all-gold (GPU / M3)** | **8a-Compact** (`W4` disk -> `fp16` load, `bi_only`) | `69.8 MB` neural download, `97.10%` `nrl`, `13.29 ms p50` M3 |
| **GPU API server (lowest latency)** | **8a-Fast** (`fp16, v4_full, B=8, τ=5`) | **`3.31–4.54 ms/s`** T4, `350 MB` peak VRAM, `97.14%` `nrl` |
| **CPU-only real-time (`< 15 ms p95`)** | **Option 5 ONNX INT8** (`tv2_int8.onnx`) | **`47.1 MB`**, zero `v4`, **`8.51 ms p50` / `14.66 ms p95`** on 2 vCPU |

**Level 3 (Distillation / Retraining from scratch): NO-GO.** Non-retrained optimizations already reach `97.10%` `nrl` at `165 MB` total disk, `194 MB` peak VRAM, and `3.3–4.5 ms/s` T4 latency. Revisit distillation only if strict `< 80 MB` total disk or `< 20 ms p95` CPU with `nrl >= 97.00%` becomes a hard product constraint.
