# Error taxonomy of the shipped model, and the cheap fixes

**Date**: 2026-12-19
**Base**: `6049290` (v0.3.1), register-balanced corpus
**Question**: which of the remaining errors come from the test data, and which from the model?

## 1. Taxonomy (all 485 errors: 453 in-domain, 32 out-of-domain)

Labels were set by rule (tone placement, beam membership, bigram evidence) and checked by hand.

| Group | in | out | Example |
|---|---:|---:|---|
| **Data:** free variant, both spellings correct | 21 | 6 | `hoà/hòa`, `giày/giầy` ×6, `hằng/hàng ngày`, `cám/cảm ơn`, `Hồng Kông/Hong Kong` |
| **Data:** number deleted from the gold | 9 | 0 | the 2017 gold has **0 digits** in 589 lines: `cách đây [3] ngày` -> `ngay` |
| **Data:** gold typo or broken line | 10 | 0 | `giái quyết` (the model wrote `giải`), `kên`, `lãi qòng`, one line with several sentences run together |
| Model: proper noun with no case cue (gold is lowercased) | 45 | 0 | `võ trung nhân` -> `vô trùng nhãn`, `ông khôi` -> `ống khói` |
| Model: beam K=8 dropped the gold form | 26 | 2 | `dở dang` -> `do đảng`, `giúp đỡ` -> `giúp đó` |
| Model: real bigram ambiguity (wrong even with correct neighbours) | 224 | 16 | `khỏi công ty` -> `khởi công ty`, `con/còn` ×13, `quý đầu năm` -> `quỹ` |
| Model: cascade (right if the neighbours were right) | 109 | 6 | `liên lạc tự động` -> `từ đồng` (`lạc từ` 906 vs `lạc tự` 84) |
| Model: number or code token | 0 | 2 | `số 02/HĐ/2025` -> `so 02/HD/2025` |
| Model: no bigram evidence for the gold | 9 | 0 | `gạ`, `thối` |

`Hương/Hường` (one out-of-domain error) is two different names, so it is in the
real-ambiguity row, not a variant.

Other defects of the 2017 gold that cost no tokens: case is broken (`Đ`, `Ư`, `Ở` were
never lowercased: `lẬp lỜ ĐÁnh`), and splitting on `.` cuts abbreviations (`tp. hcm`
becomes a line that starts with `hcm`). One article about seafood holds ~30 errors in 8
lines, so errors cluster by topic.

## 2. Fixes applied

| Fix | Where | Measured effect |
|---|---|---|
| Beam K=8 -> 10 | `Restorer(max_candidates=10)` | in 94.96 -> **95.20%**, out 96.38 -> **96.60%**, conversational 92.55 -> 93.09%; ~17% throughput (in 1,995 -> 1,657 sent/s, same process) |
| One tone-placement style in the corpus | `scripts/merge_corpus.py`, `normalize.to_old_tone_style` | 0 tokens on either gold; cased eval 90.38 -> **90.55%**; 208 unigram keys merged (`ủy` 1.31M + `uỷ` 0.20M) |
| Normalized grading | `eval.score(..., normalize=True)`, `canonical_tokens` | reported next to strict, never instead of it |
| Gold corrections | `bench/data/in_domain_fixes.json` (3 typos, 7 lines dropped) | used only by the clean line of `bench/baseline.py` |

K sweep on this corpus (in / out, sent/s in-domain):

| K | in | out | sent/s |
|---:|---:|---:|---:|
| 8 | 94.96% | 96.38% | 1,832 |
| **10** | **95.20%** | **96.60%** | 1,649 |
| 12 | 95.21% | 96.60% | 1,471 |
| 16 | 95.29% | 96.26% | 1,195 |
| none | 95.30% | 96.04% | 1,114 |

Result:

| | strict | clean |
|---|---:|---:|
| in-domain | 95.20% (8563/8995) | 95.53% (8472/8868) |
| out-of-domain | 96.60% (853/883) | 97.28% (859/883) |

Gates re-pinned to the new strict numbers (`tests/test_accuracy_gate.py`).

## 3. Not done here

- Number-transparent decoding: the corpus build drops number tokens and keeps the
  bigram chain across them (`đây ngày`), but the decoder scores `so 12` as UNK.
  Skipping numeric columns in the DP measured +1 out-of-domain token. Not applied.
- Vocabulary prune to count >= 5 (2.97M -> 0.53M types): same accuracy on both golds,
  load 6.2 -> 1.8 s, RSS 1,175 -> 539 MB. Not applied.
- The 354 ambiguity + cascade errors need context wider than a bigram (trigram or a
  small bidirectional encoder). The 45 proper-noun errors need case-aware scoring and
  a test set that keeps the input's case.
- A larger held-out test: 883 out-of-domain tokens give ±1.2 points at 95%.

## Reproduce

```bash
./scripts/fetch_corpus.sh          # merge step now writes one tone style
.venv/bin/pytest -q
.venv/bin/python bench/baseline.py  # strict + clean lines
.venv/bin/python bench/cased_eval.py
```
