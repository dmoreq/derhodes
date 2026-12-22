<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/dmoreq/vndiacritics/main/assets/brand/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/dmoreq/vndiacritics/main/assets/brand/hero-light.svg">
    <img src="https://raw.githubusercontent.com/dmoreq/vndiacritics/main/assets/brand/hero-light.png" width="800" alt="deRhodes: Vietnamese diacritic restoration">
  </picture>
</h1>

**deRhodes** restores the missing marks in Vietnamese text. Install and import it as `derhodes` (formerly `vndiacritics`).

[![CI](https://github.com/dmoreq/vndiacritics/actions/workflows/ci.yml/badge.svg)](https://github.com/dmoreq/vndiacritics/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/derhodes)](https://pypi.org/project/derhodes/)
[![Python](https://img.shields.io/pypi/pyversions/derhodes)](https://pypi.org/project/derhodes/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

</div>

Named after Alexandre de Rhodes (Đắc Lộ), whose 1651 dictionary helped establish the Latin-based Vietnamese script, building on work by Francisco de Pina, Gaspar do Amaral and others.

Turns Vietnamese typed without accents back into proper Vietnamese: `toi yeu viet nam` -> `tôi yêu việt nam`.
Pure Python, CPU only, ~97.1% token accuracy on held-out documents, ~500 sentences/s. Optionally restores letter case too (truecasing).

```bash
pip install derhodes
git clone https://github.com/dmoreq/vndiacritics && ./vndiacritics/scripts/fetch_corpus.sh   # once, see below
```

```python
from derhodes import Model

m = Model.load("vndiacritics/derhodes/data")
m.restore("toi yeu viet nam")  # 'tôi yêu việt nam'
```

More examples:

```python
m.restore("Hop dong so 02/HD/2025")  # 'Hợp đồng số 02/HD/2025'
m.restore("toi yeu viet nam", case="correct")  # 'Tôi yêu Việt Nam'
```

The corpus is **not shipped in the wheel**: `./scripts/fetch_corpus.sh` builds it once
(~3 GB of downloads, ~40 minutes, ~9 GB of scratch space in gitignored `.tmp/`) into
`derhodes/data/` of the clone — a register-balanced, cased corpus (2017 news tables +
Wikipedia + OpenSubtitles + legal statutes, see [CORPORA.md](CORPORA.md)). From an
editable install inside the clone, `Model.load()` finds it without an argument. Calling
`Model.load()` without a corpus raises an error naming that command, as does
`case="correct"` before the first build.

Command line:

```bash
./scripts/fetch_corpus.sh                    # once: build derhodes/data/
echo "toi yeu viet nam" | derhodes           # 'tôi yêu việt nam'
echo "toi yeu viet nam" | derhodes --case correct   # 'Tôi yêu Việt Nam'
derhodes --accuracy derhodes/data/eval_dev.txt
```

## Measured

Apple M3, Python 3.13, single process, no GPU.

| Dataset | Tokens | Accuracy | Sentences/s |
|---|---:|---:|---:|
| **held-out test**, 3 registers (3,000 sentences) | 54,661 | **97.10%** [96.89, 97.29] | ~500 (dev, 18 tokens/sentence) |
| **external**, sources never used for the tables (3,000 sentences) | 41,669 | **93.61%** [93.29, 93.95] | ~600 |
| `nrl-ai/vn-diacritic-eval`, 4 splits as published (1,227 sentences) | 19,534 | **93.00%** [92.51, 93.46] | ~650 |
| cased eval, `case="correct"` | 603 | **90.55%** | — |

The held-out test comes from documents that the tables never saw: every licensed
source is split by document (2% test, 2% dev) before counting, and any sentence
that also occurs in the train text is dropped (`scripts/split_docs.py`,
`scripts/make_eval.py`, [CORPORA.md](CORPORA.md)). Brackets are 95% sentence-level
bootstrap intervals. Tune on dev, report test:

| Register (held-out test) | Tokens | Accuracy | Sentence accuracy |
|---|---:|---:|---:|
| encyclopedic (Wikipedia) | 19,663 | 96.08% [95.72, 96.45] | 59.4% |
| official / legal | 24,757 | 98.50% [98.30, 98.69] | 75.1% |
| conversational (subtitles) | 10,241 | 95.66% [95.16, 96.19] | 71.7% |

The held-out dev and test golds are packaged as the **vndiacritics-holdout v1.1**
dataset: recipe, pinned sources, a per-sentence provenance index and baselines in
[dataset/README.md](dataset/README.md). The text is rebuilt locally, never committed.

The external gold measures source shift, not only unseen documents: pinned public
sentences from Tatoeba (OPUS v2023-04-12, CC BY 2.0 FR) and UD_Vietnamese-VTB
(r2.19, CC BY-SA 4.0), filtered and decontaminated as above
(`scripts/make_external_eval.py`). It chose one setting, the trigram blend
(`trigram_k`, state beam, min-count), on its sentences minus the 24 it shares with
nrl-ai; the nrl-ai grid below stays untouched.

| Register (external) | Tokens | Accuracy | Sentence accuracy |
|---|---:|---:|---:|
| conversational (Tatoeba) | 14,801 | 96.93% [96.58, 97.26] | 78.1% |
| news / narrative prose (UD-VTB) | 26,868 | 91.78% [91.32, 92.27] | 36.7% |

A new source costs about 3.5 points against held-out documents. The errors are the
model's, not the gold's: fewer than 1.3% of the gold tokens at error positions are
rare words (< 50 counts, the proxy for typos). Person names carry a large share (Tatoeba
"Tom" -> "Tôm" is 7.8% of its errors; 14.5% of UD-VTB errors are mid-sentence
capitalised tokens), and the rest are short-context function-word confusions
(`tôi`/`tới`, `bạn`/`bàn`, `nhưng`/`những`). The trigram decoder settles part of
these (+2.1 points on Tatoeba); names stay hard, because a name's
right-hand context is shared with the common word it collides with
(`Chương` vs `chương trình`).

Removed on 2026-12-19: the 2017 in-domain gold (it sits inside the 2017 news tables
and has no license) and the local copy of nom-vn's `diacritic_eval_v0` (it is
`nrl-ai/vn-diacritic-eval` `business_55`, now graded from the pinned public copy).
Why: [docs/reports/2026-12-19-data-and-test-review.md](docs/reports/2026-12-19-data-and-test-review.md).

History note: through v0.2.x the default corpus was the 2017 news tables alone
(in-domain 96.05%, conversational 89.89%). Since v0.3.0 the one shipped corpus is the
register-balanced mixture: it trades 1.09 points on the 2017 news gold for +2.66
conversational, +0.98 contracts and +0.49 news out-of-domain. The 2017 tables remain
a mixture component fetched at build time. Full history:
[docs/reports/2026-10-25-corpus-v2.md](docs/reports/2026-10-25-corpus-v2.md) and
[2026-10-26-single-corpus.md](docs/reports/2026-10-26-single-corpus.md).

Against public models on the nrl-ai grid (`bench/holdout_eval.py --split nrl`). The
model rows are copied from the
[`nrl-ai/vn-diacritic-vit5-base`](https://huggingface.co/nrl-ai/vn-diacritic-vit5-base)
card (word accuracy after NFC and punctuation normalization, GPU). derhodes is
graded strictly, on CPU. The two metrics are close but not identical:

| System | Params | formal_72 | business_55 | conv_300 | literary_800 | ms/sentence |
|---|---:|---:|---:|---:|---:|---:|
| `nrl-ai/vn-diacritic-vit5-base` | 220 M | **99.52** | 96.14 | **94.16** | 89.97 | 102-273 |
| `Toshiiiii1/..._5th` | 200 M | 98.14 | **97.81** | 93.94 | 89.40 | — |
| `nrl-ai/vn-diacritic-small` | 115 M | 91.51 | 94.44 | 90.68 | 86.33 | — |
| gpt-4o-mini | — | — | 95.37 | — | — | — |
| **derhodes** (trigram Viterbi) | 0 (tables) | 98.91 | 97.81 | **95.82** | **91.26** | ~1.5 |
| derhodes (bigram only) | 0 (tables) | 97.86 | 96.01 | 93.89 | 90.20 | ~0.8 |

| Resource | Value |
|---|---|
| Load time | ~6 s (candidate-index build dominates; case tables lazy) |
| First `case="correct"` call | +8.7 s, one-time |
| Bigram table on disk | 43 MB trie (+44 MB gzipped rebuild source) |
| Trigram table on disk | 115 MB trie (20.9 M trigrams, 4.0 M contexts) |
| Latency per sentence | p50 1.3-1.7 ms, p95 3.0-4.5 ms on a quiet machine (bigram only: p50 0.6-0.8 ms) |
| Resident memory | ~1.0-1.1 GB (default; the trigram table adds ~0.17 GB) / ~2.1 GB (after case-correct) |
| Runtime dependencies | `marisa-trie` only |

Accuracy is register-dependent: 98.50% on legal text, 95.66% on subtitles, and
91.78% on UD-VTB narrative prose with many person names.

Whitespace and letter case are preserved exactly as supplied: `restore()` copies the
original spacing and re-applies case per token, so mixed-case and punctuated input
round-trips without being normalised.

## How it works

1. **Candidate generation.** An accent-stripped syllable maps to every accented form seen in
   the corpus (`derhodes/index.py`). Gold form is present 99.87% of the time, so this is the recall
   ceiling of the whole approach.
2. **Bigram Viterbi.** Pick the highest-scoring path through the candidate lattice using
   interpolated bigram counts with an UNK penalty (`derhodes/restore.py`).
   When `tri.trie` is present (built by `scripts/build_trigrams.py`), a second-order
   Viterbi over (previous, current) states takes over: the trigram ratio is blended
   toward the bigram probability, `p = (n3 + K*p2)/(n_ctx + K)` with K=1000, and a
   context the table lacks, or a pair with no bigram (numbers, foreign words), scores
   the plain bigram. 20 states are kept per column.
   Measured: +1.52 dev, +1.57 test, +1.59 external, +1.22 nrl-ai, at ~2.5x the
   latency. Delete `derhodes/data/tri.trie` to get the bigram decoder back.
3. **Beam width 10.** Candidates are pruned by unigram count before the DP. Re-measured on
   the shipped corpus: K=8 cut the gold form for 28 of 485 errors; K=10 gains +0.24
   in-domain and +0.22 out-of-domain points for ~17% throughput. Wider beams lose
   out-of-domain accuracy.
4. **Rare-pair skip.** A pair where either word's unigram count is below `1e-4 * |V|` scores
   UNK without consulting the table. Avoids ~33% of bigram lookups; measured cost 0.01
   accuracy points. Set `Restorer(..., bigram_skip_below=0)` to disable.
5. **n1-confidence smoothing.** The bigram ratio is interpolated toward the unigram
   (`p = (n2 + K*p_uni)/(n1 + K)`, auto-scaled K) so thin-context pairs cannot outrank
   massive ones. This fixed the number-adjacency bug and gained +0.045 in-domain.
6. **Truecaser (optional).** `case="correct"` runs a statistical case decider
   (`derhodes/truecase.py`) over the restored words: per-type case frequencies,
   ratio-based sentence-initial rule, capitalized-bigram continuations, gazetteers.
7. **One tone-placement style.** `scripts/merge_corpus.py` rewrites every key to old-style
   placement (`hoà` -> `hòa`, `thuỷ` -> `thủy`, `derhodes.normalize.to_old_tone_style`)
   before summing, so the two conventions count as one word and the output never mixes
   them. Measured: no token change on either gold, cased eval +0.17.

Known limitation: `so` is not disambiguated to `số` when followed by a number
(`so 12` → `so 12`), because `đồng so` is 10x more frequent in the corpus than `đồng số`.
Fixing it needs a digit-context feature, which is a retuning change, not a bug fix.

Three details in `restore.py` are load-bearing and documented inline: the UNK penalty, the
unigram prior's position, and stripping punctuation before lookup.

## Reproduce

```bash
./scripts/fetch_corpus.sh
.venv/bin/pytest -q                          # 126 tests
.venv/bin/python bench/holdout_eval.py --split dev   # held-out dev, with 95% intervals
.venv/bin/python bench/holdout_eval.py --split test  # once per release, never for tuning
.venv/bin/python bench/holdout_eval.py --split external  # Tatoeba + UD-VTB, never for tuning
.venv/bin/python bench/holdout_eval.py --split nrl   # nrl-ai/vn-diacritic-eval as published
.venv/bin/python scripts/export_dataset.py --split-dir .tmp/corpus_v2/split  # dataset JSONL, checked against dataset/index.jsonl
.venv/bin/python bench/baseline.py           # dev accuracy + throughput
.venv/bin/python bench/cased_eval.py         # case='correct' accuracy
```

## Research Highlights (Dec 2026)

Beyond the shipped pure-Python library (`v0.4.0`), `experiments/` reproduces our
hybrid neural + quantization study (all strict token accuracy, `skipped == 0`,
strictly decontaminated across all four eval suites):

| Option | Neural Disk | Peak RAM/VRAM | Latency | `dev` | `test` | `external` | `nrl` |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `derhodes v0.4.0` (CPU tables) | 0 MB | ~1.1 GB RSS | ~1.5 ms CPU | 97.55% | 97.44% | 94.39% | 93.96% |
| **Opt 5** (`TaggerV2` ONNX INT8) | 47.1 MB | low (no `v4`) | 8.5 ms p50 (2 vCPU) | 98.28% | 98.41% | 96.99% | 96.52% |
| **Opt 6+** (`T=1.8, lam=5, B=16, τ=5`) | 83.0 MB | ~350–450 MB\* | **7.7 ms p50** (M3 MPS) | 98.54% | 98.65% | 97.21% | 96.95% |
| **8a-Compact** (`W4A16`, `bi_only`) | **69.8 MB** | 194 MB VRAM | 5.9–10.0 ms (T4) | 98.61% | 98.64% | 97.45% | **97.10%** |
| **8a-Fast** (`fp16`, `v4_full`, `B=8, τ=5`) | 255.4 MB | 350 MB VRAM | **3.3–4.5 ms** (T4) | 98.70% | **98.77%** | 97.55% | **97.14%** |
| **Stage 3** (5 models, `B=64`) | 667.0 MB | — | 107–126 ms (T4) | **98.71%** | 98.76% | **97.65%** | **97.16%** |

*\*With Exp B `marisa_trie + mmap` unigram index (`1,095 MB -> 35.6 MB` RSS, `6.66 s -> 11.6 ms` load).*

- Master study: [docs/reports/2026-12-22-vietnamese-diacritic-restoration-study.md](docs/reports/2026-12-22-vietnamese-diacritic-restoration-study.md)
- Efficiency & deployment analysis: [docs/reports/2026-12-22-deployment-and-efficiency-analysis.md](docs/reports/2026-12-22-deployment-and-efficiency-analysis.md)
- Full report archive: [docs/README.md](docs/README.md) · Reproduction scripts: [experiments/README.md](experiments/README.md) · Raw JSON: [results/README.md](results/README.md)

## Repository Layout

```text
derhodes/       # Core pure-Python library (marisa-trie only; zero torch)
experiments/    # Reproducible neural training, decoding, quantization, and M3/T4 benchmarks
results/        # Canonical machine-readable JSON snapshots
bench/          # Statistical & holdout evaluation harnesses
dataset/        # vndiacritics-holdout v1.1 recipe & provenance index
scripts/        # Deterministic corpus & eval build scripts
docs/           # Synthesis reports, archive index, and USAGE.md
tests/          # Unit tests & accuracy gates
```

## Before you use this

Read **[docs/USAGE.md](docs/USAGE.md)** — it documents accuracy per text type
(news 98.5%, contracts 95.1%, **conversational 89.9%**) and three confirmed bugs that
matter in practice, including a numeric token corrupting its neighbouring words.

## Limitations

- Punctuation is split with a regex tuned to these corpora; exotic separators may pass through.
- Proper nouns and foreign words are left unchanged when absent from the vocabulary, which is
  correct for names but wrong for loanwords that should carry diacritics.
- Person names that are also common words (`Thanh`/`thành`, `Hải`/`hai`, `Tom`/`tôm`)
  are the largest single error class on text from new sources: 14.5% of UD-VTB
  errors are capitalised tokens mid-sentence.

## Roadmap

- ~~Case correction~~ — shipped 2026-10-25 as `case="correct"` (90.38% case-sensitive
  on the cased eval). See
  [docs/reports/2026-10-25-case-correction.md](docs/reports/2026-10-25-case-correction.md).
- ~~Conversational register~~ — largely closed by the mixture (89.89% → 92.55%).
- Persist the candidate index at corpus-build time: index construction is now
  the load bottleneck (6.8s of the 7.4s load); a marisa-backed index
  would cut the default load to well under 2 s.

## Data & license

Code: MIT (see [LICENSE](LICENSE)). The diacritic-restoration corpus is **not**
redistributed: it is extracted at setup time from
[tienthanhdhcn/Vietnamese-Accent-Prediction](https://github.com/tienthanhdhcn/Vietnamese-Accent-Prediction)
at a pinned commit and verified by SHA-256, because that repository carries no
license. Do not commit anything under `derhodes/data/`. The public eval sets
(Tatoeba, UD-VTB, `nrl-ai/vn-diacritic-eval`) are fetched at pinned versions and
never committed.
