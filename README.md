# vndiacritics — Vietnamese diacritic restoration

[![CI](https://github.com/dmoreq/vndiacritics/actions/workflows/ci.yml/badge.svg)](https://github.com/dmoreq/vndiacritics/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/vndiacritics)](https://pypi.org/project/vndiacritics/)
[![Python](https://img.shields.io/pypi/pyversions/vndiacritics)](https://pypi.org/project/vndiacritics/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Turns Vietnamese typed without accents back into proper Vietnamese: `toi yeu viet nam` -> `tôi yêu việt nam`.
Pure Python, CPU only, ~95.5% token accuracy on held-out documents, ~1.6k sentences/s. Optionally restores letter case too (truecasing).

```bash
pip install vndiacritics
git clone https://github.com/dmoreq/vndiacritics && ./vndiacritics/scripts/fetch_corpus.sh   # once, see below
```

```python
from vndiacritics import Model

m = Model.load("vndiacritics/vndiacritics/data")
m.restore("toi yeu viet nam")  # 'tôi yêu việt nam'
```

More examples:

```python
m.restore("Hop dong so 02/HD/2025")  # 'Hợp đồng số 02/HD/2025'
m.restore("toi yeu viet nam", case="correct")  # 'Tôi yêu Việt Nam'
```

The corpus is **not shipped in the wheel**: `./scripts/fetch_corpus.sh` builds it once
(~3 GB of downloads, ~40 minutes, ~9 GB of scratch space in gitignored `.tmp/`) into
`vndiacritics/data/` of the clone — a register-balanced, cased corpus (2017 news tables +
Wikipedia + OpenSubtitles + legal statutes, see [CORPORA.md](CORPORA.md)). From an
editable install inside the clone, `Model.load()` finds it without an argument. Calling
`Model.load()` without a corpus raises an error naming that command, as does
`case="correct"` before the first build.

Command line:

```bash
./scripts/fetch_corpus.sh                    # once: build vndiacritics/data/
echo "toi yeu viet nam" | vndiacritics       # 'tôi yêu việt nam'
echo "toi yeu viet nam" | vndiacritics --case correct   # 'Tôi yêu Việt Nam'
vndiacritics --accuracy vndiacritics/data/in_domain.txt
```

## Measured

Apple M3, Python 3.13, single process, no GPU.

| Dataset | Tokens | Accuracy | Sentences/s |
|---|---:|---:|---:|
| **held-out test**, 3 registers (3,000 sentences) | 54,642 | **95.52%** [95.27, 95.76] | — |
| **external**, sources never used for the tables (3,000 sentences) | 41,669 | **92.02%** [91.65, 92.37] | — |
| in-domain news (589 sentences, the 2017 upstream gold; legacy, see below) | 8995 | 95.21% | ~1,630 |
| out-of-domain, all registers (55 sentences, nom-vn CC0 = `nrl-ai/vn-diacritic-eval` `business_55`) | 777 | **96.01%** | ~1,650 |
| cased eval, `case="correct"` | 603 | **90.55%** | — |

The held-out test comes from documents that the tables never saw: every licensed
source is split by document (2% test, 2% dev) before counting, and any sentence
that also occurs in the train text is dropped (`scripts/split_docs.py`,
`scripts/make_eval.py`, [CORPORA.md](CORPORA.md)). Brackets are 95% sentence-level
bootstrap intervals. Tune on dev, report test:

| Register (held-out test) | Tokens | Accuracy | Sentence accuracy |
|---|---:|---:|---:|
| encyclopedic (Wikipedia) | 19,644 | 94.12% [93.66, 94.56] | 48.4% |
| official / legal | 24,757 | 97.49% [97.24, 97.73] | 62.0% |
| conversational (subtitles) | 10,241 | 93.47% [92.85, 94.07] | 59.4% |

The held-out dev and test golds are packaged as the **vndiacritics-holdout v1**
dataset: recipe, pinned sources, a per-sentence provenance index and baselines in
[dataset/README.md](dataset/README.md). The text is rebuilt locally, never committed.

The external gold measures source shift, not only unseen documents: pinned public
sentences from Tatoeba (OPUS v2023-04-12, CC BY 2.0 FR) and UD_Vietnamese-VTB
(r2.19, CC BY-SA 4.0), filtered and decontaminated as above
(`scripts/make_external_eval.py`). It is never used for tuning.

| Register (external) | Tokens | Accuracy | Sentence accuracy |
|---|---:|---:|---:|
| conversational (Tatoeba) | 14,801 | 94.87% [94.40, 95.32] | 66.0% |
| news / narrative prose (UD-VTB) | 26,868 | 90.45% [89.98, 90.94] | 29.9% |

A new source costs about 3.5 points against held-out documents. The errors are the
model's, not the gold's: fewer than 1.3% of the gold tokens at error positions are
rare words (< 50 counts, the proxy for typos). Person names carry a large share (Tatoeba
"Tom" -> "Tôm" is 7.8% of its errors; 14.5% of UD-VTB errors are mid-sentence
capitalised tokens), and the rest are short-context function-word confusions
(`tôi`/`tới`, `bạn`/`bàn`, `nhưng`/`những`) that a bigram cannot settle.

The 2017 in-domain gold is inside the 2017 news tables (its own typos occur there
exactly once), so it measures recall of seen text, not generalization: removing its
counts costs 0.55 points. It stays as a comparability number only.
[docs/reports/2026-12-19-data-and-test-review.md](docs/reports/2026-12-19-data-and-test-review.md).

`bench/baseline.py` also prints a *clean* line: the in-domain gold with three typos
fixed and seven broken lines dropped (`bench/data/in_domain_fixes.json`), both golds
graded with `score(..., normalize=True)`, under which tone-placement style
(`hoà`/`hòa`) and free spelling variants (`giầy`/`giày`, `hàng ngày`/`hằng ngày`) are
not errors. Clean: in-domain 95.55%, out-of-domain 96.78%. The gates grade the raw
gold strictly. Why: [docs/reports/2026-12-19-error-taxonomy.md](docs/reports/2026-12-19-error-taxonomy.md).

History note: through v0.2.x the default corpus was the 2017 news tables alone
(in-domain 96.05%, conversational 89.89%). Since v0.3.0 the one shipped corpus is the
register-balanced mixture: it trades 1.09 points on the 2017 news gold for +2.66
conversational, +0.98 contracts and +0.49 news out-of-domain. The 2017 tables remain
a mixture component fetched at build time. Full history:
[docs/reports/2026-10-25-corpus-v2.md](docs/reports/2026-10-25-corpus-v2.md) and
[2026-10-26-single-corpus.md](docs/reports/2026-10-26-single-corpus.md).

Per register (out-of-domain):

| Register | Tokens | Accuracy |
|---|---:|---:|
| news | 206 | **99.03%** |
| official documents | 178 | 95.51% |
| contracts | 205 | **96.59%** |
| conversational | 188 | **92.55%** |

| Resource | Value |
|---|---|
| Load time | 7.4 s (candidate-index build dominates; case tables lazy) |
| First `case="correct"` call | +8.7 s, one-time |
| Bigram table on disk | 43 MB trie (+44 MB gzipped rebuild source) |
| Resident memory | ~1.1 GB (default) / ~2.1 GB (after case-correct) |
| Runtime dependencies | `marisa-trie` only |

Accuracy is register-dependent by about 6.5 points. Conversational text is the weakest
register; news and official text are strong.

Whitespace and letter case are preserved exactly as supplied: `restore()` copies the
original spacing and re-applies case per token, so mixed-case and punctuated input
round-trips without being normalised.

## How it works

1. **Candidate generation.** An accent-stripped syllable maps to every accented form seen in
   the corpus (`vndiacritics/index.py`). Gold form is present 99.87% of the time, so this is the recall
   ceiling of the whole approach.
2. **Bigram Viterbi.** Pick the highest-scoring path through the candidate lattice using
   interpolated bigram counts with an UNK penalty (`vndiacritics/restore.py`).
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
   (`vndiacritics/truecase.py`) over the restored words: per-type case frequencies,
   ratio-based sentence-initial rule, capitalized-bigram continuations, gazetteers.
7. **One tone-placement style.** `scripts/merge_corpus.py` rewrites every key to old-style
   placement (`hoà` -> `hòa`, `thuỷ` -> `thủy`, `vndiacritics.normalize.to_old_tone_style`)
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
.venv/bin/pytest -q                          # 120 tests
.venv/bin/python bench/holdout_eval.py --split dev   # held-out dev, with 95% intervals
.venv/bin/python bench/holdout_eval.py --split test  # once per release, never for tuning
.venv/bin/python bench/holdout_eval.py --split external  # Tatoeba + UD-VTB, never for tuning
.venv/bin/python scripts/export_dataset.py --split-dir .tmp/corpus_v2/split  # dataset JSONL, checked against dataset/index.jsonl
.venv/bin/python bench/baseline.py           # accuracy + throughput, both golds
.venv/bin/python bench/register_accuracy.py  # per-register breakdown
.venv/bin/python bench/cased_eval.py         # case='correct' accuracy
```

## Before you use this

Read **[docs/USAGE.md](docs/USAGE.md)** — it documents accuracy per text type
(news 98.5%, contracts 95.1%, **conversational 89.9%**) and three confirmed bugs that
matter in practice, including a numeric token corrupting its neighbouring words.

## Limitations

- Punctuation is split with a regex tuned to these corpora; exotic separators may pass through.
- Proper nouns and foreign words are left unchanged when absent from the vocabulary, which is
  correct for names but wrong for loanwords that should carry diacritics.
- Conversational text remains the weakest register (6.5 points below news on the
  shipped corpus); the mixture already closed 2.7 of the original 8.65-point gap.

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
license. Do not commit anything under `vndiacritics/data/`. The out-of-domain
evaluation set is CC0 ([nom-vn](https://github.com/nom-vn)).
