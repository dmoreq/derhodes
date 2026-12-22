# Research experiments

This directory holds the scripts for training, decoding, quantization and latency measurement behind the [restoration study](../docs/reports/2026-12-22-vietnamese-diacritic-restoration-study.md) and the [efficiency analysis](../docs/reports/2026-12-22-deployment-and-efficiency-analysis.md).

The `derhodes` package does not depend on this directory or on PyTorch. Install the research dependencies with:

```bash
pip install -e ".[research]"
```

## Layout

| Directory | Files | Purpose |
| :--- | :--- | :--- |
| `neural/` | `lm_tok.py`, `lm_model.py`, `tagger_v2.py` | Shared tokenizer (`32,768` vocab), causal `AccentedLM`, bidirectional `TaggerV2` |
| `neural/` | `prep_lm_data.py`, `train_lm.py`, `train_tagger_v2.py`, `train_tv2_refine.py` | Decontaminated corpus prep (`excl_all.npz`) and Colab T4 training loops |
| `neural/` | `eval_v2.py`, `rescore.py`, `eval_tv2_refine.py` | Stage 1 decoder, Stage 2–3 beam rescorer (5-fold CV), 2-pass `TaggerV2-Refine` eval |
| `benchmarks/` | `fill_matrix.py`, `bench_opt8_lite.py`, `quant_opt8.py` | Full matrix eval, `fp16`/chunked CE/gating/`v4` ablation, `W8/W4` & CPU ONNX INT8 |
| `benchmarks/` | `exp_opt6_zero.py`, `bench_opt6_mmap_m3.py`, `bench_local_8a_compact.py`, `bench_local_opt6.py` | Option 6+ `T/lam` alignment, compact `mmap` index, real Apple M3 MPS/CPU benchmarks |

## Environment variables

`VN_ROOT` defaults to the repository root. On a remote machine, such as Colab, set both paths:

```bash
VN_ROOT=/content/repo VD_DATA=/content/repo/v4_data python3 experiments/neural/rescore.py --mode eval ...
```

## Reproduction

```bash
# Stage 3 one-shot grading (requires .tmp/neural/lm/*_best.pt and v4 tables)
python3 experiments/neural/rescore.py --mode eval --device cuda \
  --sets ext-tune,dev,test,external,nrl \
  --taggers-v2 .tmp/neural/lm/tagger_v2_best.pt,.tmp/neural/lm/tv2_big_best.pt \
  --lm-vocab .tmp/neural/lm/lm_vocab.json \
  --lms .tmp/neural/lm/lm_l2r_best.pt,.tmp/neural/lm/lm_r2l_best.pt,.tmp/neural/lm/lm_big_best.pt \
  --beam 64 --weights 1.771,0.250,1.151,1.161,1.433,1.093,0.717,0.466,1.179

# Option 6+ compact mmap unigram index benchmark (CPU only, marisa-trie + numpy)
python3 experiments/benchmarks/bench_opt6_mmap_m3.py

# Option 8a-Lite gating & v4 ablations (remote GPU recommended)
python3 experiments/benchmarks/bench_opt8_lite.py --task s1 --out results/s1_results.json
python3 experiments/benchmarks/bench_opt8_lite.py --task s2 --out results/s2_results.json
```

Checkpoints (`*.pt`) and corpora are stored under `.tmp/`, which git ignores. They are not distributed, so the commands need models that you train yourself.
