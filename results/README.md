# Recorded results

These JSON files hold the measurements cited in the documentation. Results of the shipped decoder on each evaluation set are in `bench/holdout_*.json`.

## `2026-12-22_docs/`

Measurements of deRhodes 0.4.0 cited in [EVALUATION.md](../docs/EVALUATION.md), on an Apple M3.

| File | Contents | Script |
| :--- | :--- | :--- |
| `runtime.json` | Load time, memory, latency and throughput on `dev` | `runtime.py` |
| `error_families_ext_tune.json` | Error types on `ext-tune` | `error_families.py` |
| `cased_eval.json` | Accuracy of `case="correct"` on 40 sentences | `bench/cased_eval.py` |

## `2026-12-21_opt6_opt8/`

Measurements of the neural research systems, cited in the [restoration study](../docs/reports/2026-12-22-vietnamese-diacritic-restoration-study.md) and the [efficiency analysis](../docs/reports/2026-12-22-deployment-and-efficiency-analysis.md).

| File | Hardware | Contents |
| :--- | :--- | :--- |
| `s1_results.json` | Colab T4 | `fp32` vs `fp16` + chunked CE, `margin_tau` / `beam` sweep, `b=1` percentiles, shared-prefix ratio |
| `s2_results.json` | Colab T4 | `v4` table ablations (`full`, `no_tri`, `bi_only`, `v4_free`) with refit 5-fold CV weights |
| `s3_results.json` | Colab T4 | GPU weight-only quantization (`fp16`, `w8a16`, `w4a16_hybrid`, `w4a16_full`) |
| `s4_results.json` | Colab 2 vCPU | CPU ONNX dynamic INT8 export sizes, latency, and RSS (`n=150` conversational slice) |
| `phase2_results.json` | Colab T4 | One-shot grading across all 5 golds for `8a-Fast`, `8a-Balanced`, `8a-Compact`, `8a-NoV4` (`skipped == 0`) |
| `local_m3_opt6.json` | Apple M3 (16 GB) | Real M3 MPS (`fp16`) and CPU (`fp32`) latency and RSS for Option 6 (`B=32/16/8`, `τ=∞/5.0`) |
| `opt6_expA.json` | Colab T4 | `T × lam × oov_pen` sweep on `ext-tune` + one-shot all-5-gold grading |
| `exp_opt6_mmap_m3.json` | Apple M3 (16 GB) | `uni.tsv` vs `marisa_trie` + `mmap` CSR cold-load, RSS, and disk comparison |
| `opt6_refine_eval.json` | Colab T4 | Full fine-tune `TaggerV2-Refine` (`p1`, `p2_nov4`, `opt6+v4`) across all 5 golds |
| `opt6_refine_frozen_eval.json` | Colab T4 | Frozen-backbone `TaggerV2-Refine` (`refine_proj` only) across all 5 golds |

`bench_local_8a_compact.py` stopped at its final CPU check after it had printed the M3 GPU results. Those figures are recorded only in the efficiency analysis.
