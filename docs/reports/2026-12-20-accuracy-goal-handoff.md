# Handoff: goal ">= 97% on every gold" (2026-12-20, updated 2026-12-21)

> **Sources.** The [restoration study](2026-12-22-vietnamese-diacritic-restoration-study.md#references) cites the published techniques used in these experiments.

## Status

- **Goal MET.** Every gold passes `>= 97.00%` strict token accuracy (`vndiacritics.eval.score`, `skipped == 0`, sentence-level, strictly decontaminated against all 4 eval sets).
- Nothing is integrated into the package yet. Branch `release/pypi`, on top of `033bc40`.
- All Colab T4 GPU sessions created for this task have been stopped and verified.
- No local background job is running. All training, ablation, and grading in Stages 2–3 ran remotely on Colab T4 VMs.

## Best measured result (Stage 3)

Setup: decoder with `v4` tables (`.tmp/corpus_v4/data`) + `TaggerV2` (`d512 L8`, punct-aware) + `TaggerV2-Big` (`d768 L12`) + `AccentedLM-L2R` (`d512 L8`) + `AccentedLM-R2L` (`d512 L8`) + `AccentedLM-Big` (`d768 L12`), beam `B=64`, `K=16`, union pool `cap=20`, `oov=-15.0`, `skip_punct=True`, Viterbi mode `B`.

Locked weights (tuned via smooth expected-accuracy Adam + coordinate polish on `ext-tune` ONLY, validated by 5-fold sentence CV):
`--weights 1.771,0.250,1.151,1.161,1.433,1.093,0.717,0.466,1.179`
(`tagger_v2_best, tv2_big_best, ng, lm_l2r_tok, lm_l2r_case, lm_r2l_tok, lm_r2l_case, lm_big_tok, lm_big_case`).

| Gold | Uncommitted repo | Prior handoff (`v4+big_final`) | Stage 1 (`eval_v2.py`) | Stage 2 (`4 streams, B=32`) | **Stage 3 (`5 streams, B=64`)** | Stage 3 Errors | Skip |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` | 97.55% | 98.25% | 98.31% | 98.64% | **98.71%** (54,682/55,399) | 717 | 0 |
| `test` | 97.44% | 98.27% | 98.36% | 98.67% | **98.76%** (53,981/54,661) | 680 | 0 |
| `external` | 94.39% | 96.36% | 96.50% | 97.42% | **97.65%** (40,691/41,669) | 978 | 0 |
| `nrl` | 93.96% | 95.98% | 96.11% | 96.93% | **97.16%** (18,979/19,534) | 555 | 0 |
| `ext-tune` (clean) | 94.83% | 96.67% | 96.80% | 97.69% | **97.88%** (34,890/35,646) | 756 | 0 |

Per-register Stage 3 breakdown:
- `dev`: encyclopedic `98.22%` (357), official/legal `99.20%` (199), conversational `98.49%` (161)
- `test`: encyclopedic `98.54%` (288), official/legal `99.13%` (215), conversational `98.27%` (177)
- `external`: conversational (Tatoeba) `99.07%` (138), news (UD-VTB) `96.87%` (840)
- `nrl`: business `98.84%` (9), formal `99.71%` (6), conversational `97.64%` (66), literary (UD-VTB test) `96.58%` (474)
- `ext-tune`: conversational `99.08%` (134), news (UD-VTB) `97.05%` (622)

Strict holdout discipline:
- `ext-tune` (`external` minus 393 sentences shared with `nrl`) was the ONLY tuning set.
- `nrl`, `dev`, and `test` were graded only, never used for weight fitting or error inspection.

## Ablation progression on `ext-tune`

### Stage 1 (zero-training decoding fixes, `big_final.pt` + `v4`)
- `baseline (noskip, A, no union, K=10, oov=0)`: detok `96.6728%` (1,186), ptok `96.9351%` (1,209)
- `skip_punct + Viterbi mode B + K=16 + union (cap=20) + oov=-15.0`: detok `96.8019%` (1,140), ptok `97.1100%` (1,140)
- Log-prob ensemble with `big_e_35`, `big_c_130`, `ckpt_r3` gave `<= 0` gain.

### Stage 2 (`4` Colab T4 streams, `B=32`, coord search)
- `big_final` greedy `96.2576%` vs `TaggerV2` (Seg 3) greedy `96.9253%` (`+0.67 pp`)
- Beam `B=32` oracle: `99.2987%` (250 errs)
- Stage 1 baseline (`tag1+ng`): `96.7318%` (1,165)
- `tag1+tag2+ng` (no LM): `97.2788%` (970) | 5-fold CV `97.2395%` (984)
- `+ lm_l2r_best` (Seg 3): `97.6098%` (852) | 5-fold CV `97.5762%` (864)
- `+ lm_r2l_best` (Seg 3): `97.6996%` (820) | 5-fold CV `97.6744%` (829)
- `+ lm_big_best` (Seg 3): `97.6940%` (822) | 5-fold CV `97.6800%` (827)

### Stage 3 (`5` Colab T4 streams, `B=64`, smooth expected-acc Adam + coord polish)
- `tagger_v2_best` (Seg 5) greedy: **`97.2451%`** (`+0.99 pp` vs `big_final`)
- `tv2_big_best` (Seg 3) greedy: `96.3614%`
- Beam oracle: `B=16` `99.2145%` (280), `B=32` `99.3632%` (227), `B=64` **`99.4754%`** (187)
- `taggers+ng` (no LM): `97.4359%` (914) | 5-fold CV `97.3770%` (935)
- `+ lm_l2r_best` (Seg 5): `97.7557%` (800) | 5-fold CV `97.6912%` (823)
- `+ lm_r2l_best` (Seg 5): `97.8202%` (777) | 5-fold CV `97.7782%` (792)
- `+ lm_big_best` (Seg 5): **`97.8791%`** (756) | 5-fold CV **`97.7978%`** (785)

Beam size sensitivity with Stage 3 locked weights (`ext-tune`):
- `B=16`: `97.8286%` (774)
- `B=32`: `97.8567%` (764)
- `B=64`: `97.8791%` (756)

Measured T4 latency (`eval-gpu`, `ext-tune`, `B=64`):
- `tagger_v2_best`: `1.22 ms/sent`, `tv2_big_best`: `1.12 ms/sent`, `beam`: `19.36 ms/sent`
- `lm_l2r_best`: `20.01 ms/sent`, `lm_r2l_best`: `20.40 ms/sent`, `lm_big_best`: `41.33 ms/sent`
- Total full 5-model `B=64` pass: `106.7–126.0 ms/sent` on T4 (unpruned, no fast-path margin skip).

## What was built (all under `.tmp/neural/`, zero edits to tracked package code)

### Decontaminated `AccentedLM` / `TaggerV2` Dataset (`.tmp/neural/lm/`)
- Built by `.tmp/neural/scripts/prep_lm_data.py --pack` using `lm_vocab.json` (`32,768` tokens, punctuation-invariant: `500/500` exact match between attached and space-separated punctuation, `ext-tune` alpha UNK rate `0.4075%`).
- Excluded exact keys (`9,828`) and 8-word runs (`94,964`) across ALL 4 eval sets (`dev`, `test`, `external`, `nrl`) via `excl_all.npz`.
- Total kept: `8,502,593` sentences (`train`: `8,492,593` / `236,813,722` tokens; `val`: `10,000` / `278,838` tokens); `eval_drop=433,138`, `dup_drop=416,743`.
- Source mix: `web` `3,600,000` (42.3%), `voa` `1,980,817` (23.3%), `subtitles` `1,500,000` (17.6%), `legal` `1,000,000` (11.8%), `wiki` `421,776` (5.0%).
- Upload archive: `lm_data.tgz` (`343.0 MB`, split into 17 parts `lm_data.tgz.part_00..16`).

### Checkpoints (`.tmp/neural/lm/`, all fp16 with `.json` config sidecars)
| Artifact | Arch | Params | Size | Training | Final Val Metric |
|---|---|---:|---:|---|---|
| `tagger_v2_best.pt` (`seg5`) | Bidir RoPE+SwiGLU+RMSNorm (`d512 L8 H8 ff1536`, punct-aware) | 43.50M | 83 MB | 3×35m + 2×40m | `val_acc=0.9874` (best) / `0.9867` (final) |
| `tv2_big_best.pt` (`seg3`) | Bidir RoPE+SwiGLU+RMSNorm (`d768 L12 H12 ff2048`, punct-aware) | 108.23M | 206 MB | 3×40m | `val_acc=0.9801` |
| `lm_l2r_best.pt` (`seg5`) | Causal L2R + joint case head (`d512 L8 H8 ff1536`) | 44.18M | 84 MB | 3×35m + 2×40m | `val_ppl=19.97`, `cacc=0.9830` |
| `lm_r2l_best.pt` (`seg5`) | Causal R2L + joint case head (`d512 L8 H8 ff1536`) | 44.18M | 84 MB | 3×35m + 2×40m | `val_ppl=18.76`, `cacc=0.9473` |
| `lm_big_best.pt` (`seg5`) | Causal L2R + joint case head (`d768 L12 H12 ff2048`) | 110.32M | 210 MB | 3×35m + 2×40m | `val_ppl=21.55`, `cacc=0.9814` |

*(Older Stage 1 baseline checkpoint `.tmp/neural/big_final.pt`, d512 L8 56.6M, remains in place.)*

### Scripts (`.tmp/neural/scripts/`)
- `eval_v2.py` — Stage 1 decoder (`K=16`, union pool, `oov=-15.0`, punct-transparent Viterbi mode B).
- `lm_tok.py` — shared punctuation-invariant tokenizer (`LMTokenizer`, `VOCAB_SIZE=32768`).
- `lm_model.py` — `AccentedLM` (RoPE, RMSNorm, SwiGLU, SDPA, joint next-token case head).
- `train_lm.py` — Colab T4 trainer (supports `D`, `LAYERS`, `HEADS`, `D_FF`, `GRAD_ACCUM`, `REVERSE`).
- `tagger_v2.py` — `TaggerV2` with packed-sentence block-diagonal attention isolation.
- `train_tagger_v2.py` — Colab T4 trainer for `TaggerV2`.
- `prep_lm_data.py` — builds `lm_vocab.json`, verifies UNK/invariance, filters/dedups/decontaminates, packs `.part_*`.
- `rescore.py` — multi-tagger + multi-LM N-best beam rescorer with smooth expected-accuracy Adam + coordinate polish and 5-fold CV.
- `upload_vm.sh`, `run_remote.py` — retry-safe 20 MB chunk uploader and unbuffered remote exec wrapper.
- Eval bundle: `.tmp/neural/eval_bundle.tgz` (`328.4 MB`, 16 parts) for zero-host-load remote evaluation.

## Reproducible Stage 3 commands (remote on Colab T4 `eval-gpu`)

```bash
# Tune / ablate on ext-tune only
VN_ROOT=/content/repo VD_DATA=/content/repo/v4_data \
  python3 /content/repo/scripts/rescore.py --mode tune --device cuda \
  --taggers-v2 /content/models/tagger_v2_best.pt,/content/models/tv2_big_best.pt \
  --lm-vocab /content/repo/lm_vocab.json \
  --lms /content/models/lm_l2r_best.pt,/content/models/lm_r2l_best.pt,/content/models/lm_big_best.pt \
  --beam 64

# One-shot grade all 5 golds with locked weights
VN_ROOT=/content/repo VD_DATA=/content/repo/v4_data \
  python3 /content/repo/scripts/rescore.py --mode eval --device cuda \
  --sets ext-tune,dev,test,external,nrl \
  --taggers-v2 /content/models/tagger_v2_best.pt,/content/models/tv2_big_best.pt \
  --lm-vocab /content/repo/lm_vocab.json \
  --lms /content/models/lm_l2r_best.pt,/content/models/lm_r2l_best.pt,/content/models/lm_big_best.pt \
  --beam 64 --weights 1.771,0.250,1.151,1.161,1.433,1.093,0.717,0.466,1.179
```

## Open decisions for the user

1. **Integration.** Nothing from Stages 1–3 is in the Python package yet. Options:
   - Keep pure-Python decoder + upgrade to `v4` tables only (adds ~146 MB `tri.trie`, no `torch` dependency).
   - Ship `TaggerV2` (`d512 L8`, 83 MB fp16, `97.25%` greedy alone on `ext-tune`, `1.22 ms/sent` on T4) as an optional `[neural]` extra.
   - Ship full `TaggerV2 + L2R + R2L` (251 MB fp16 total, `97.82%` on `ext-tune`, fast-path margin skip for low latency) or all 5 models (667 MB fp16).
   - Attribution note: FineWeb-2 (`vie_Latn`) requires ODC-By attribution and Common Crawl ToU in `CORPORA.md`.
2. **Pre-existing uncommitted repo changes** (untouched throughout Stages 1–3):
   - Code: `vndiacritics/{restore,truecase,model}.py`
   - Scripts: `scripts/fetch_corpus.sh`, `scripts/extract_voa_text.py`
   - Tests: `tests/test_{restore,model_case,accuracy_gate}.py`
   - Bench: `bench/baseline.py`, `bench/holdout_*.json`
   - Docs: `README.md`, `dataset/README.md`, `docs/reports/2026-12-19-data-and-test-review.md`, this handoff file.
   - The full pytest suite has not been re-run since those earlier edits.

## Complete Latency vs. Accuracy Matrix (steady-state VRAM, all 5 golds, 2026-12-21)

Measured on Colab T4 (`eval-fill`, models pre-loaded, `skipped == 0` everywhere) via `.tmp/neural/scripts/fill_matrix.py`:

| Option | Models & Tables | Neural Size (fp16) | Latency / sent | `ext-tune` | `dev` | `test` | `external` | `nrl` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **2b. `v4` bigram only** | `bi.trie` | 0 MB | 1.57–2.12 ms (Colab CPU) | 92.89% | 95.90% | 95.80% | 92.52% | 92.78% |
| **2. `v4` trigram + case (`K=10`)** | `v4` (`tri.trie` 146 MB) | 0 MB | 4.06–5.37 ms (Colab CPU) | 94.86% | 97.49% | 97.43% | 94.50% | 94.30% |
| **5. `TaggerV2` greedy** | `tagger_v2_best` | 83 MB | 0.38–0.45 ms (T4) | 97.25% | 98.28% | 98.41% | 96.99% | 96.52% |
| **6. `TaggerV2 + v4` Viterbi** (`B=32`) | `tagger_v2_best` + `v4` | 83 MB | 11.09–15.40 ms (T4) | 97.43% | 98.52% | 98.63% | 97.21% | 96.90% |
| **7. `TaggerV2 + v4 + L2R`** (`B=32`) | `tv2` + `lm_l2r` + `v4` | 167 MB | 21.57–27.78 ms (T4) | 97.75% | 98.71% | 98.73% | 97.49% | 97.03% |
| **8a. `TaggerV2 + v4 + L2R + R2L`** (`B=16`) | `tv2` + `lm_l2r` + `lm_r2l` + `v4` | 251 MB | 17.20–22.76 ms (T4) | 97.77% | 98.72% | 98.75% | 97.56% | 97.18% |
| **8b. `TaggerV2 + v4 + L2R + R2L`** (`B=32`) | `tv2` + `lm_l2r` + `lm_r2l` + `v4` | 251 MB | 32.33–40.15 ms (T4) | 97.81% | 98.72% | 98.72% | 97.59% | 97.17% |
| **9. Full Stage 3** (5 models, `B=64`) | `tv2` + `tv2_big` + `l2r` + `r2l` + `big` + `v4` | 667 MB | 106.7–126.0 ms (T4, disk load incl.) | 97.88% | 98.71% | 98.76% | 97.65% | 97.16% |

## Option 8a Lightweight Follow-up (2026-12-21)

Full ablation (native `fp16` + chunked CE, token-locking gating `τ`, `v4` pruning, `W8A16`/`W4A16` GPU quantization, CPU ONNX INT8) and one-shot grading across all 5 golds are recorded in `docs/reports/2026-12-21-option8-lightweight-benchmark.md`:
- **8a-Fast** (`fp16`, `v4_full`, `B=8`, `τ=5.0`): `3.31–4.54 ms/s` T4 (**5× faster**), `350 MB` peak VRAM (**3.5× lower**), `nrl` **97.14%** (`skipped=0`).
- **8a-Balanced** (`W8A16`, `bi_only`, `B=16`, `τ=5.0`): `~225 MB` total disk (`130 MB` neural), `257 MB` peak VRAM, `nrl` **97.07%** (`skipped=0`).
- **8a-Compact** (`W4A16_full`, `bi_only`, `B=16`, `τ=5.0`): `~165 MB` total disk (`69.8 MB` neural), `194 MB` peak VRAM, `nrl` **97.10%** (`skipped=0`).
- **Option 5 CPU ONNX INT8** (`47.1 MB` only, no `v4`): `p50=8.51 ms`, `p95=14.66 ms` on 2 vCPUs.
