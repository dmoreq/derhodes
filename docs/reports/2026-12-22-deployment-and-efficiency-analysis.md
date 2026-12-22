# Deployment and efficiency analysis

**Date**: 2026-12-22\
**Companion**: [restoration study](2026-12-22-vietnamese-diacritic-restoration-study.md), which defines the systems and evaluation sets\
**Data**: [results/2026-12-21_opt6_opt8/](../../results/README.md)

## Abstract

We measure latency, memory, load time and disk size for the research systems on three platforms: a Colab NVIDIA T4, a Colab CPU with 2 virtual cores, and an Apple M3 with 16 GB of memory.

- **Index.** A memory-mapped unigram index reduces memory from 1,095.3 MB to 35.6 MB and load time from 6.66 s to 11.6 ms.
- **GPU inference.** Native `fp16` weights, chunked cross-entropy and confidence gating reduce latency on the T4 from 17.2-22.8 ms to 3.31-4.54 ms per sentence. Peak GPU memory falls from 1,235.6 MB to 350.2 MB.
- **4-bit weights on Apple silicon.** Unfused 4-bit layers are slower than `fp16` on the M3: the median latency is 48.99 ms against 13.29 ms. They are useful for storage, not for execution.

## 1. System

```mermaid
flowchart LR
    In["Unaccented text"] --> Tagger["Tagger"]
    Tagger --> Gate{"Margin above threshold?"}
    Gate -- "Yes, all words" --> Out["Restored text"]
    Gate -- "No" --> Beam["Beam search with n-gram tables"]
    Beam --> LM["Language models, optional"]
    LM --> Out
```

The gate fixes words for which the tagger has a clear margin. If every word is fixed, the sentence skips the search and the language models. This happens for 20% to 43% of sentences, depending on the set and the threshold. Early-exit models use the same principle inside a single network (Schwartz et al., 2020).

The [study](2026-12-22-vietnamese-diacritic-restoration-study.md#24-models) cites the sources of the model architecture and the training method.

## 2. Methods

Latency is reported as the median (p50) and 95th percentile (p95) for single sentences (`b=1`), and as the mean per sentence in batches of 64 (`b=64`). The M3 measurements in section 4.4 use 100 single sentences and 150 batched sentences with PyTorch 2.16.0. Accuracy is strict token accuracy on `nrl`.

## 3. Results

| Configuration | Target Hardware | Neural Disk | Total Disk | Peak VRAM / RAM | `b=1` p50 / p95 | `b=64` ms/s | `nrl` |
| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: |
| `v4` trigram + case | Colab CPU | 0 MB | 268.6 MB | ~1,648 MB RSS | — | 4.06–5.37 ms | 94.30% |
| **Opt 5** (`TaggerV2` ONNX INT8) | Colab 2 vCPU | **47.1 MB** | **47.1 MB** | low (no `v4`) | **8.51 / 14.66 ms** | — | 96.52%\* |
| **Opt 5** (`TaggerV2` `fp16`) | M3 MPS | 83.0 MB | 83.0 MB | low (no `v4`) | **4.79 / 8.64 ms** | — | 96.52% |
| **Opt 6+** (`T=1.8, lam=5, B=16, τ=5`) | M3 MPS | 83.0 MB | ~327 MB | ~350–450 MB\*\* | **7.74 / 14.88 ms** | **1.87 ms** | 96.95% |
| **Opt 6+** (`B=8, τ=5`) | M3 CPU (`fp32`) | 83.0 MB | ~327 MB | ~350–450 MB\*\* | 35.86 / 74.61 ms | 12.85 ms | 96.95% |
| **8a-Fast** (`fp16, v4_full, B=8, τ=5`) | Colab T4 | 255.4 MB | ~524 MB | 350 MB VRAM | — | **3.31–4.54 ms** | **97.14%** |
| **8a-Balanced** (`W8, bi_only, B=16, τ=5`) | Colab T4 | 130.2 MB | ~225 MB | 257 MB VRAM | — | 4.84–7.96 ms | **97.07%** |
| **8a-Compact** (`W4` naive, `bi_only`) | Colab T4 | **69.8 MB** | ~165 MB | **194 MB VRAM** | — | 5.87–9.95 ms | **97.10%** |
| **8a-Compact** (`W4` naive, `bi_only`) | M3 MPS | **69.8 MB** | ~165 MB | 1,564 MB RSS\*\*\* | 48.99 / 238.81 ms | 21.97 ms | **97.10%** |
| **8a-bi_only** (`fp16` native) | M3 MPS | 255.4 MB | ~350 MB | 1,564 MB RSS\*\*\* | **13.29 / 55.67 ms** | **17.61 ms** | **97.07%** |
| **8a-INT8** (`B=8, τ=4`, ONNX) | Colab 2 vCPU | 132.8 MB | ~401 MB | 2,316 MB RSS | 14.2 / 366.7 ms | — | ~97.1% |

*\*Accuracy on the full set. On a sample of 150 conversational sentences, the model reached 99.11% and the `v4` n-gram decoder 97.01%.*\
*\*\*Projected: the measured memory less the saving from the memory-mapped index. Not measured directly.*\
*\*\*\*Measured before the memory-mapped index was added.*

In the table, `T` is the temperature, `lam` the search weight, `B` the beam width, and `τ` the gating threshold. `v4_full` includes all n-gram tables, and `bi_only` only the bigram table.

## 4. Analysis

### 4.1 GPU memory

The first implementation converted `fp16` weights to `fp32` (507.3 MB) and stored `fp32` scores for the full vocabulary of 32,768 entries at every position. Keeping `fp16` and computing the cross-entropy over 256 rows at a time reduced the peak from 1,235.6 MB to 350.2 MB. Accuracy changed by -0.006 points. Source: `s1_results.json`.

### 4.2 CPU memory and load time

The package reads `uni.tsv` (47.6 MB, 3.13M types) into a Python dictionary, which takes 463.6 MB and 1.30 s. The candidate index adds 631.7 MB and 5.36 s. The compact index keeps the 1.35M types with a count of at least 2 in a `marisa_trie` with memory-mapped arrays:

| Quantity | Python dictionary | Memory-mapped trie |
|---|---:|---:|
| Disk | 47.6 MB | 23.35 MB |
| Load time | 6.66 s | 11.6 ms |
| Memory | 1,095.3 MB | 35.6 MB |

This index requires NumPy and is not part of the package. Source: `exp_opt6_mmap_m3.json`.

### 4.3 Shared prefixes and gating

Caching shared prefixes would help little. With a beam of 16, the hypotheses share only 12.26% (left to right) and 12.79% (right to left) of their prefix tokens. Gating with a threshold of 5.0 made the system 4 to 5 times faster, because it reduces the number of hypotheses and skips the language models for easy sentences.

### 4.4 4-bit weights on Apple silicon

| Stage | `W4A16` naive (`b=1`) | `fp16` native (`b=1`) | `W4A16` naive (`b=64`) | `fp16` native (`b=64`) |
| :--- | ---: | ---: | ---: | ---: |
| `TaggerV2` | 28.88 ms | **3.60 ms** | 1.69 ms | 1.32 ms |
| Beam (`v4_bi_only`) | 0.64 ms | 0.44 ms | 0.37 ms | 0.37 ms |
| `L2R + R2L` | 46.42 ms | **15.19 ms** | 19.91 ms | 15.92 ms |
| **Total mean** | **75.93 ms** | **19.24 ms** | **21.97 ms** | **17.61 ms** |

The 4-bit weights use plain rounding in groups of 128, without the calibration data that GPTQ (Frantar et al., 2023) and AWQ (Lin et al., 2024) use. Without fused kernels, Metal unpacks the 4-bit weights on every call. On this platform the weights should be stored in 4 bits (69.8 MB) and converted to `fp16` once when the model is loaded. This adds 185 MB of memory.

## 5. Recommendations

| Scenario | Configuration | Reason |
|---|---|---|
| Python library with few dependencies | deRhodes 0.4.0 | Pure Python; 97.44% on `test` |
| Local application on Apple silicon | Option 6+ with the memory-mapped index | 7.74 ms p50; 96.95% on `nrl` |
| Small download with at least 97% on `nrl` | 8a-Compact, stored in 4 bits and run in `fp16` | 69.8 MB of neural weights; 97.10% on `nrl`; 13.29 ms p50 on the M3 |
| GPU server | 8a-Fast | 3.31-4.54 ms per sentence on a T4; 350 MB of GPU memory; 97.14% on `nrl` |
| CPU server | Option 5 in ONNX INT8 | 47.1 MB; 8.51 ms p50 and 14.66 ms p95 on 2 virtual cores |

Only the first configuration is released. The others are research prototypes.

We do not recommend training a smaller distilled model now, because the compact systems already meet the 97% target on `nrl`. This would change if a product needed less than 80 MB of total disk space, or a p95 latency below 20 ms on a CPU with at least 97% on `nrl`.

## 6. Limitations

- Each platform was measured on one machine, so results across platforms are not comparable.
- Some memory figures are projections or predate later improvements, as marked in section 3.
- The accuracy figures share the limits in the [study, section 5](2026-12-22-vietnamese-diacritic-restoration-study.md#5-threats-to-validity).
- The partial output of `bench_local_8a_compact.py` was not saved as a result file. Its M3 measurements are recorded only in this report.

## References

- E. Frantar, S. Ashkboos, T. Hoefler and D. Alistarh (2023). [GPTQ: Accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). *ICLR*.
- J. Lin et al. (2024). [AWQ: Activation-aware weight quantization for LLM compression and acceleration](https://arxiv.org/abs/2306.00978). *MLSys*.
- R. Schwartz, G. Stanovsky, S. Swayamdipta, J. Dodge and N. A. Smith (2020). [The right tool for the job: Matching model and instance complexities](https://aclanthology.org/2020.acl-main.593/). *ACL*.
