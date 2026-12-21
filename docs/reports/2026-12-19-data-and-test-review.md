# Review of the training data and the test sets, and a protocol for building them

**Date**: 2026-12-19
**Base**: `5e66909` (beam K=10, one tone style, normalized grading)
**Question**: can the current numbers be trusted as estimates of real-world accuracy? If not, how do we build data that can be trusted?

## 0. Outcome

| # | Finding | Evidence | Severity |
|---|---|---|---|
| F1 | The in-domain test set is **inside** the 2017 training tables | All 4 gold-typo bigrams (`suất kên`, `kên đến`, `lãi qòng`, `qòng quý`) occur exactly once in the 2017 table and 0 times in 730M other tokens | High |
| F2 | Contamination inflates the in-domain score by **0.55 pp** | Same tables minus the test's own counts: strict 95.20 -> **94.65%**, clean 95.53 -> **94.99%** (+49 errors, +11%) | High |
| F3 | Both golds double as the dev set | At least 5 knobs were tuned on them (`bigram_conf_k`, `max_candidates`, `bigram_skip_below`, lite pruning, gold fixes); 16 scripts read them; no held-out set | High |
| F4 | The out-of-domain set is too small to rank changes | 883 tokens; 95% CI [95.22, 97.93]; per register ±2.5-3.6 pp; one token = 0.11 pp; the gates sit 0.10 pp under the point estimate | High |
| F5 | The test inputs are not realistic | in-domain: lowercased, 0 digits, broken case; out-of-domain: 1 author, ≤20 tokens per line, formulaic; full accent stripping is the only input condition | Medium |
| F6 | ~20% of Wikipedia tokens are markup or non-prose | The extractor does not run `html.unescape`, so `&lt;ref&gt;` survives; tables 11.8%, text inside tags 4.7%, titles 2.1%, categories 1.1% | Medium |
| F7 | No dedup, no weighting, and one source has no license and no raw text | 8-12% duplicate lines per source; mixture weight = raw mass; the 2017 tables cannot be decontaminated or deduplicated at source | Medium |

No out-of-domain sentence appears verbatim in the training text. The 8-gram overlap is boilerplate of the contract and official registers. That is register realism, not leakage (section 2.2).

## 1. Inventory

### 1.1 Training sources (token mass from each `build-*/uni.tsv`)

| Source | Tokens | Share | Register | License | Raw text kept | Doc ids |
|---|---:|---:|---|---|---|---|
| 2017 news tables (`tienthanhdhcn` @ `290ad7d`) | 400.5M | 35.4% | news | **none** | no (tables only) | no |
| Legal documents (HF `th1nhng0`) | 329.5M | 29.1% | official / legal | CC BY 4.0 | yes | to check (`content_html` is the only column read now) |
| OpenSubtitles v2024 (vi side) | 251.1M | 22.2% | conversational | ODC-BY | yes | no in the moses zip; per-film files exist in other OPUS formats |
| Wikipedia `20261001`, every 2nd article | 150.0M | 13.3% | encyclopedic | CC BY-SA 3.0 | yes | yes (page title) |

### 1.2 Test sets

| Set | Lines / sentences | Tokens | Source | Gold origin | Used for |
|---|---:|---:|---|---|---|
| in-domain (`vndiacritics/data/in_domain.txt`) | 589 / 602 | 8,995 | upstream `datasets/test.txt`, 2017 news | the same preprocessed text as the training tables | gate, tuning, error analysis |
| out-of-domain (`bench/data/diacritic_eval_v0.txt`) | 55 / 73 | 883 | hand-written 2026-04-25 by nom-vn, CC0; published as `nrl-ai/vn-diacritic-eval` `business_55` (53/55 exact) | 1 author, no second check | gate, tuning, per-register report |
| cased (`bench/data/cased_eval_v0.txt`) | 55 | - | hand-written 2026-10-25, CC0 | 1 author | truecaser |

## 2. Findings

### 2.1 F1-F2: the in-domain gold is part of the training data

Upstream has no split procedure. The README reports accuracy "on test.txt", and the test text has the
same preprocessing as the n-gram input (lowercased, digits removed). Three tests, each on the
per-source bigram tables:

| Probe | in-domain gold | out-of-domain gold (control) |
|---|---:|---:|
| bigram OOV against the 2017 table | **0.17%** | 1.56% |
| bigram OOV against Wikipedia (150M) | 4.87% | 1.56% |
| bigram types found **only** in the 2017 table | 236 | 0 |
| ... of which the 2017 count is exactly 1 | 45 (`lãi qòng`, `gạ arsenal`, `vff quý`, `manơcanh bộ`) | 0 |
| gold-typo bigrams with 2017 count = 1 and 0 elsewhere | **4 / 4** | - |

A typo bigram such as `lãi qòng` cannot occur once in 400M tokens of news by chance and also occur in a
held-out test. The single occurrence is the test sentence itself.

**Effect.** `.tmp/decontam/` holds the shipped tables minus the gold's own unigram and bigram counts,
with the lite rule (drop merged bigrams < 2) applied again. This is the model you would get had
the test been held out.

| Tables | in strict | in clean | out strict | out clean |
|---|---:|---:|---:|---:|
| shipped | 95.20% (432 err) | 95.53% (396) | 96.60% (30) | 97.28% (24) |
| decontaminated | **94.65%** (481) | **94.99%** (444) | 96.60% (30) | 97.28% (24) |

The out-of-domain score is unchanged, which confirms the subtraction touches only the leaked counts.
The lite profile already hides part of the leak: it drops merged singletons, and 45 of the leaked
bigram types were 2017-only singletons. The `--profile full` tables leak more.

### 2.2 Out-of-domain overlap (raw text, case-folded, NFC)

| Source | 6-gram types matched | lines touched | 8-gram types matched | lines touched |
|---|---:|---:|---:|---:|
| Wikipedia | 58 / 504 | 27 / 55 | 6 / 394 | 3 / 55 |
| Subtitles | 28 / 504 | 17 / 55 | 3 / 394 | 2 / 55 |
| Legal | 94 / 504 | 28 / 55 | 21 / 394 | 9 / 55 |
| any source | - | 42 / 55 | - | 11 / 55 |

The exact-sentence search finds 0 of the 55 lines. The 8-gram hits are formulas:
`kể từ ngày ký kết hợp đồng`, `theo quy định pháp luật hiện hành`, `có giá trị pháp lý như nhau`.
Real contracts repeat these formulas, so the overlap is realistic. It does explain why contracts
(96.59%) score above conversational text (93.09%).

### 2.3 F3: test reuse

| Decision taken by looking at the golds | Where |
|---|---|
| `bigram_conf_k = 1000` ("maximizes both golds") | `bench/ab_confidence.py`, `model.json` |
| `max_candidates = 10` | K sweep, `docs/reports/2026-12-19-error-taxonomy.md` |
| `bigram_skip_below` = 1e-4 × vocabulary size | `bench/archive/skip_threshold.py` |
| lite pruning "no accuracy cost on any gold corpus" | `CORPORA.md` |
| gold corrections and exclusions | `bench/data/in_domain_fixes.json` |
| gate thresholds (0.10 pp under the measured value) | `tests/test_accuracy_gate.py` |

Each choice is small. Together they make the golds a dev set, so the reported numbers are
optimistic by an unknown amount (adaptive overfitting, Recht et al. 2019).

### 2.4 F4: statistical power

| Set | Accuracy | Errors | Binomial 95% ± | Sentence bootstrap 95% | 1 token |
|---|---:|---:|---:|---|---:|
| in-domain | 95.20% | 432 | 0.44 pp | [94.64, 95.76] | 0.011 pp |
| out-of-domain | 96.60% | 30 | 1.19 pp | [95.22, 97.93] | 0.113 pp |
| contracts | 96.59% | 7 | 2.49 pp | [94.14, 98.57] | 0.49 pp |
| official | 95.51% | 8 | 3.04 pp | [92.63, 98.27] | 0.56 pp |
| conversational | 93.09% | 13 | 3.63 pp | [88.83, 97.19] | 0.53 pp |
| news | 99.03% | 2 | 1.34 pp | [97.70, 100.0] | 0.49 pp |

- Errors cluster: the worst 10% of sentences hold 45% (in) and 53% (out) of the errors. The bootstrap interval is ~1.3× the binomial one (design effect ≈ 1.6), so a token count alone overstates precision.
- No per-register difference in the README is significant. The out-of-domain improvement from K=10 (+2 tokens) is inside the noise.
- The gate fires on a 1-token regression. It is a regression detector, not a quality claim.

**Correction (found while implementing section 4).** The out-of-domain rows above grade 883
tokens, but 106 of them are the file's `#` license header: `bench/baseline.py` and the gate
split the raw file. `eval.read_gold` now drops comment lines. The real figure is **96.14%
on 777 tokens** with the old tables, the same as the line-split gate always reported.

### 2.5 F5: representativeness of the golds

| Property | in-domain | out-of-domain |
|---|---|---|
| digit tokens | **0** (removed upstream) | 21 |
| sentences with any uppercase letter | 84 / 602 (only stray `Đ`, `Ư`, `Ở`) | 64 / 73 |
| new-style tone placement (`hoà`) | 0 | 4 |
| duplicate sentences | 3 | 2 |
| length (tokens), median / max | 13 / 52 | 13 / 20 |
| time | 2017 | 2026 |
| annotators | none (source text) | 1 |

Input condition: every test strips all accents with `strip_accent_keep_case`. Real input also
contains partial diacritics, Telex/VNI residue (`dduowcj`), typos and mixed English. None is measured.

### 2.6 F6-F7: training corpus hygiene

| Check | 2017 | Wikipedia | Subtitles | Legal |
|---|---:|---:|---:|---:|
| unaccented forms (`duoc`, `nguoi`, `khong`, ...) / all forms | 0.020% | 0.029% | 0.006% | 0.018% |
| duplicate lines (10% sample) | n/a | 11.6% | 8.9% | 8.4% |
| lines ≥4 words with no Vietnamese diacritic (1/1000 sample) | n/a | 28.2% | 0.00% | 6.2% |
| non-prose token share (1/200 sample) | n/a | ~20% | - | - |

- Accent-free text in the corpus is negligible: it is not a cause of errors.
- Wikipedia: `scripts/extract_wiki_text.py:clean_text` matches `<ref ...>` and `<tag>`, but the dump stores them escaped (`&lt;ref&gt;`). Reproduction: `clean_text('... Séc.&lt;ref&gt;abc&lt;/ref&gt; ...')` returns the markup unchanged. Category links survive as `Thể loại:...` lines, and `align=center` table rows pass the 50%-letters filter.
- Mixture weights equal raw token mass, so the 2017 news gets 35% because it is large, not because the target users need 35% news.
- The 2017 source has no raw text. It cannot be deduplicated, filtered, or split, and it carries the leak of 2.1.

## 3. Protocol for building the data

These steps follow standard practice and need no choice from you:

1. **Split before counting.** Assign each document to train, dev or test by a hash of its document id: `blake2b(source + doc_id) mod 100` -> 0-1 test, 2-3 dev, rest train. Split by document (Wikipedia page, legal document, film), never by line, because lines of one document share names and formulas (Gorman & Bedrick 2019). `fetch_corpus.sh` builds tables from the train part only.
2. **Decontamination gate.** Before a release, report the 8-gram overlap and the exact-sentence overlap of every test set against the train text. Fail on any exact sentence. Keep `.tmp/decontam`-style subtraction as a check for sources without raw text (Lee et al. 2022 found train-test overlap in >4% of standard validation sets).
3. **Dev for tuning, test for reporting.** Every sweep (`ab_confidence.py`, K, skip threshold, pruning) reads dev only. Test runs once per release; the result goes in the changelog.
4. **Size from a power target.** For ±0.5 pp at 96% with design effect 1.6, each register needs ≈ 9,400 tokens (≈ 700 sentences). For four registers: ≈ 2,800 sentences in test and as many in dev. For a ±0.3 pp overall claim: ≈ 26,000 tokens.
5. **Report intervals and paired tests.** Report accuracy with a sentence-level bootstrap 95% CI, plus sentence accuracy. A/B results use a paired bootstrap or McNemar test (Dror et al. 2018). Gates use non-inferiority: the new lower CI bound must stay above the old point estimate minus a set margin.
6. **Gold quality and a variant policy.** The gold is the source's original diacritized text, so no labeling step is needed. Run a syllable-validity check (a Vietnamese syllable grammar). Two people review ≥300 sampled sentences; report agreement on the tokens they dispute and adjudicate. Write the accepted variant list (`hòa/hoà`, `giày/giầy`) into the dataset card, not only into `eval.canonical_tokens`.
7. **Several input conditions.** Keep full stripping as the main track. Add separate tracks for partial diacritics (keep a random 30-70% of the marks), Telex/VNI residue, and typos (generated from the same gold, seeded).
8. **Clean the training text.** `html.unescape` before the tag regexes. Drop table, infobox and category lines. Deduplicate exact lines per source (≈ 8-12%), and near-duplicates with MinHash for subtitles. Keep only lines with enough diacritic density (the filter of the Náplava et al. 2018 12-language pipeline). Remeasure `bigram_conf_k` on dev after any mixture change.
9. **Document the dataset.** Extend `CORPORA.md` into a datasheet (Gebru et al. 2021) and data statement (Bender & Friedman 2018): sources, versions with SHA-256, split rule, filters with removal counts, register weights, known gaps, variant policy, licenses.
10. **Keep the 2017 gold as a legacy metric only.** Label it "contaminated, comparability only", and report the decontaminated number next to it.

### 3.1 The open choice: where the new test text comes from

| | A. Document holdout from current sources | B. New multi-author set | C. Real user input |
|---|---|---|---|
| Mechanism | Hold out 1-2% of the documents in legal, Wikipedia and subtitles by id hash (step 1). Add Wikipedia pages created after `20261001` as a time holdout | 3-5 people write or collect ≈ 700 sentences per register, under CC0, with cross-review | Collect accent-free text that people really typed (chat, forms, search), and have two annotators restore it |
| Trade-off | Large and cheap, with a natural gold and an exact license. Needs the doc-id work in two extractors. No licensed news source, so the news register is missing or comes from Wikinews | Covers registers the sources lack (news, chat, business). Costs ≈ 40-80 hours of writing and review. Text written for a test is cleaner than real text | The only set that measures the real input distribution, including partial marks and typos. Needs consent and PII scrubbing, and a gold is harder to agree on |
| Fails when | Held-out documents still share boilerplate with train documents of the same publisher. The time holdout catches only part of it | Authors write in a narrow style. Overlap with the train text is not checked | Volume stays below the power target in step 4, or the text cannot be published, so results are not reproducible |

## 4. Implemented: option A, document holdout (2026-12-19)

| Piece | Where |
|---|---|
| document markers in the extracts (content otherwise byte-identical, checked with `cmp`) | `extract_wiki_text.py` (page title), `extract_legal_text.py` (parquet `id`) |
| split by `blake2b(source:id) mod 100`: 0-1 test, 2-3 dev | `scripts/split_docs.py`; subtitles use blocks of 500 lines (no film ids in the moses zip) |
| tables from the train split only | `fetch_corpus.sh`: `build-SRC.train/` |
| golds: 1,000 sentences per register per split, ≤2 per document, template filter, drop sentences seen in train | `scripts/make_eval.py` -> `vndiacritics/data/eval_{dev,test}.txt` |
| grading with sentence-bootstrap intervals and sentence accuracy | `eval.bootstrap_ci`, `eval.read_registers`, `bench/holdout_eval.py` |
| comment lines no longer graded | `eval.read_gold` (baseline, ab_confidence, gates, CLI) |
| dev gate at the lower 95% bound; test never read by CI | `tests/test_accuracy_gate.py::test_held_out_dev` |

Held-out documents: wiki 13,026 test / 13,105 dev pages, legal 3,436 / 3,342 documents,
subtitles 1,198 / 1,197 blocks. Candidates dropped because the same sentence sits in a train
document: wiki 3.3%, subtitles 4.9%, legal **28.0%** (statute boilerplate).

**Leak size on dev.** The old tables contain the held-out documents; the new ones do not.

| Register (dev) | old tables | train-split tables | Δ |
|---|---:|---:|---:|
| encyclopedic | 94.06% | 93.82% | -0.24 |
| official / legal | 97.66% | 97.62% | -0.04 |
| conversational | 94.27% | 94.06% | -0.21 |
| overall (55,395 tokens) | 95.71% | **95.57%** [95.32, 95.80] | -0.14 |

**Test, graded once** (54,642 tokens): **95.52% [95.27, 95.76]**, normalized 95.68%,
sentence accuracy 56.6%. Per register: encyclopedic 94.12%, official / legal 97.49%,
conversational 93.47%. Dev and test agree within 0.05 points.

**Legacy golds on the train-split tables:** in-domain 95.21% (+1 token), out-of-domain
96.01% (746/777, -1 token); clean 95.55% / 96.78%; cased eval 90.55% (unchanged). Gates
re-pinned: out-of-domain >= 95.90%, unigram types >= 2.85M (2,893,479 after the split).

**Not changed, measured on dev only.** `bigram_conf_k` sweep on dev with the new tables:
1,000 -> 95.57%, 3,000 -> 95.62%, **10,000 -> 95.68%**, 30,000 -> 95.64%, 100,000 -> 95.47%.
`model.json` keeps 1,000; moving to 10,000 is a separate, dev-tuned change.

Not done: Wikipedia time holdout (needs a newer dump), the extractor `html.unescape` fix
(F6), dedup (F7), human review of the gold sample (step 6), extra input tracks (step 7).

### 4.1 External gold: source shift (public sources, not option B)

Held-out documents share their sources with the tables. To measure source shift,
`scripts/make_external_eval.py` builds a third gold from pinned public text no table
used: Tatoeba (OPUS v2023-04-12, CC BY 2.0 FR) and UD_Vietnamese-VTB (r2.19,
CC BY-SA 4.0). It uses the same `eligible` filter and the same train decontamination
as `make_eval.py` (Tatoeba lost 3.4%, mostly to subtitles; UD-VTB lost 2 sentences).

| Register (external) | Tokens | Accuracy | Sentence accuracy |
|---|---:|---:|---:|
| conversational (Tatoeba) | 14,801 | 94.87% [94.40, 95.32] | 66.0% |
| news / narrative (UD-VTB) | 26,868 | 90.45% [89.98, 90.94] | 29.9% |
| overall | 41,669 | **92.02%** [91.65, 92.37] | 48.0% |

Normalized grading changes nothing (+0.02): tone-placement style is not the cause.

| Error analysis | Tatoeba | UD-VTB |
|---|---:|---:|
| errors | 760 | 2,566 |
| gold token rare (< 50 counts in `uni.tsv`), typo proxy | 1.2% | 0.8% |
| mid-sentence capitalised token (names) | 5.1% | 14.5% |
| top confusions | `tom`->`tôm` 51, `tôi`->`tới` 18, `bạn`->`bản` 15 | `nhưng`->`những` 26, `nhu`->`như` 22, `hải`->`hai` 19 |

Reading: gold noise is small; the loss is the model's. UD-VTB is narrative news
prose (feature stories, crime reports) with many person names, the register the
three licensed sources cover least. The 3.5-point gap between held-out documents
(95.52%) and new sources (92.02%) is the honest size of the domain-shift problem, and
the case for a longer context than a bigram.

Gate: `test_external` at the lower bound, 91.65%. Not a tuning target.

### 4.2 Packaged as a dataset

The dev and test golds are now **vndiacritics-holdout v1** ([dataset/README.md](../../dataset/README.md)).
Against four public sets (nrl-ai eval, Tatoeba, UD-VTB, Owennn), 0 of 6,000 sentences
match exactly and 3 are near duplicates (≥ 50% shared 6-grams). The other local golds
do not qualify: out-of-domain v0 is nrl-ai `business_55`; cased v0 is too small (604
tokens); the 2017 in-domain gold has no license and sits inside the 2017 tables.
`scripts/export_dataset.py` maps each sentence to its source document and checks the
rebuild against the committed index. Reference baselines on test: identity 17.31%,
most frequent unigram form 74.78%, vndiacritics 95.52%.

### 4.3 Duplicates removed, public grid (2026-12-19)

| Removed | Why | Replaced by |
|---|---|---|
| `bench/data/diacritic_eval_v0.txt` (55 sentences) | 53/55 exact, 55/55 near copies of `nrl-ai/vn-diacritic-eval` `business_55` | `eval_nrl.txt`: all 4 nrl-ai splits, pinned @ `dded1e09`, unfiltered |
| 2017 in-domain gold (`in_domain.txt`) and `bench/data/in_domain_fixes.json` | inside the 2017 tables (F1); no upstream license | held-out dev (tuning, `baseline.py`, `ab_confidence.py`, `error_taxonomy.py`) |
| 3 near duplicates in dev/test | ≥ 50% of their 6-grams in Tatoeba or Owennn | next hash-ordered candidates; dataset v1.1 |
| `bench/register_accuracy.py`, `bench/register_results.json` | per-register v0 report | `bench/holdout_eval.py` (any split) |

New numbers: dev 95.56% [95.32, 95.80], test 95.53% [95.28, 95.77], nrl-ai grid
91.78% [91.27, 92.29]. Gates: nrl-ai ≥ 91.27% (both tokenisations), dev ≥ 95.32%,
external ≥ 91.65% (re-pinned in 4.4).

On the nrl-ai grid, the bigram model is level with 200-220 M-parameter ViT5 models.
The ViT5 numbers come from the model card, with punctuation-normalized grading:

| Split | vndiacritics | `nrl-ai/vn-diacritic-vit5-base` | `Toshiiiii1/..._5th` |
|---|---:|---:|---:|
| formal_72 | 97.86 | 99.52 | 98.14 |
| business_55 | 96.01 | 96.14 | 97.81 |
| conversational_300 | 93.89 | 94.16 | 93.94 |
| literary_800 | **90.20** | 89.97 | 89.40 |

### 4.4 Pruned trigram decoder (2026-12-19)

The error analysis put about half of the external errors at gold bigrams that are
seen but outvoted. A trigram oracle (gold context assumed) favoured the gold form
in 44-48% of the errors on external and nrl-ai.

- **Table.** `scripts/build_trigrams.py` counts trigrams and their context counts
  on the train split of wiki, legal and subtitles (4.5 GB, about 15 minutes). The
  2017 tables have no raw text. After the merge, rows below count 2 are dropped:
  20.9 M trigrams and 4.0 M contexts in a 115 MB trie.
- **Decoder.** `Restorer._viterbi2` runs a second-order Viterbi over (previous,
  current) states, keeping the best 20 per column. It scores
  `p = (n3 + K*p2)/(n_ctx + K)`.
- **Fallback.** A context the table lacks scores the plain bigram. So does a pair
  whose bigram is unseen. Blending such a pair (a number, a foreign word) only
  shrinks it by the context's mass, so a frequent context lost to a rare one in
  front of every number: `tang 12.5% trong nam 2025` became `trồng nấm`, which
  `tests/test_documented_weaknesses.py` caught.
- **Tuning protocol.** Settings were chosen on external minus the 24 sentences it
  shares with nrl-ai. nrl-ai, dev and test were graded only with the chosen
  setting. Correction (4.7): the true overlap is 393 sentences.

The sweep ran before the unseen-pair fallback. The last row is the shipped decoder.

| Setting (external-tune) | Accuracy |
|---|---:|
| bigram (before) | 92.00% |
| K=100 | 92.95% |
| K=300 | 93.37% |
| K=1000, 20 states, min-count 2 | 93.56% |
| K=3000 | 93.52% |
| K=10000 | 93.32% |
| K=1000, 10 states / 40 states | 93.47% / 93.56% |
| K=1000, min-count 5 (46 MB trie) | 93.25% |
| **K=1000, 20 states, min-count 2, unseen-pair fallback** | **93.60%** (K=300: 93.46, K=3000: 93.55) |

| Gold | Bigram | Trigram | Delta |
|---|---:|---:|---:|
| dev | 95.56% [95.32, 95.80] | 97.08% [96.87, 97.27] | +1.52 |
| test | 95.53% [95.28, 95.77] | 97.10% [96.89, 97.29] | +1.57 |
| external | 92.02% [91.65, 92.37] | 93.61% [93.29, 93.95] | +1.59 |
| nrl-ai | 91.78% [91.27, 92.29] | 93.00% [92.51, 93.46] | +1.22 |

| nrl-ai split | Bigram | Trigram | `nrl-ai/vn-diacritic-vit5-base` (card) |
|---|---:|---:|---:|
| formal_72 | 97.86 | 98.91 | 99.52 |
| business_55 | 96.01 | 97.81 | 96.14 |
| conversational_300 | 93.89 | 95.82 | 94.16 |
| literary_800 | 90.20 | 91.26 | 89.97 |

The cost is speed. Dev throughput drops from 1,280 to about 500 sentences/s. p50
latency rises from 0.6-0.8 ms to 1.3-1.7 ms, and resident memory grows by about
0.17 GB.

The gates were re-pinned at the new lower bounds: dev >= 96.87%, external >= 93.29%,
nrl-ai >= 92.51%.

Still open:

- UD-VTB and literary gain least (+1.1 to +1.3): 28-29% of their errors have no
  trigram evidence at all.
- Story-character names ("ông Chương") remain the largest single error class there.

### 4.5 Restart prior and case evidence

Two cheap fixes, found by grading the trigram decoder's remaining errors.

| Fix | Mechanism |
|---|---|
| Restart prior | After an unknown token (number, foreign word, punctuation-only token) every candidate scored the same UNK, so a rare bigram decided alone: `Điều 7 cùa Quy định` (23 / 2,889 beats 37,699 / 13.6 M). Now the word scores UNK plus its unigram log-probability. Pre-existing; the bigram decoder had it too. |
| Case evidence | For a title-case token inside a sentence, each candidate form f earns `log((title_mid(f)+1)/(lower(f)+title_mid(f)+2)) + log(cased_bigram(prev, Title(f))+1)`, from `case.tsv` and `case_bi.tsv` (32 MB `case.trie`). Trigram decoder, column 2 on. |

| Setting | ext-tune | nrl-ai | dev |
|---|---:|---:|---:|
| trigram (4.4) | 93.60 | 93.00 | 97.08 |
| + punctuation bridge | — | 93.46 | — |
| + punctuation bridge + restart prior | — | 93.51 | — |
| + restart prior | 93.72 | 93.65 | 97.26 |
| + restart prior + case emission (w=1) | 93.96 | 93.67 | 97.36 |
| + restart prior + case bigram (wb=1) | 93.85 | 93.64 | 97.39 |
| **+ restart prior + both (w=1, wb=1)** | **94.02** | **93.67** | **97.41** |
| same, case evidence also on column 1 | 94.04 | — | 97.40 |

The case weights were chosen on ext-tune. The restart prior was chosen over the
punctuation bridge on nrl-ai, so nrl-ai is no longer fully untouched for this step.
Column 1 changed +9 / -4 errors (noise) and is not used. A variant that also used
evidence from lowercase tokens cost 0.5 on dev and is not used.

| Gold | Before (4.4) | After | Delta |
|---|---:|---:|---:|
| dev | 97.08% [96.87, 97.27] | 97.41% [97.23, 97.58] | +0.33 |
| test | 97.10% [96.89, 97.29] | 97.32% [97.12, 97.50] | +0.22 |
| external | 93.61% [93.29, 93.95] | 94.03% [93.71, 94.34] | +0.42 |
| nrl-ai | 93.00% [92.51, 93.46] | 93.67% [93.20, 94.11] | +0.67 |
| cased eval, `case="correct"` | 90.55% | 90.71% | +0.16 |

nrl-ai splits: formal 98.91 (=), business 97.68 (-0.13, 1 token), conversational
95.89 (+0.07), literary 92.20 (+0.94). Throughput is unchanged (506 sentences/s on
dev); resident memory is about 1.14 GB. Gates re-pinned: dev >= 97.23%, external
>= 93.71%, nrl-ai >= 93.20%.

Where the remaining errors sit (exact 3-gram and 4-gram counts over the 4.5 GB
train text, before these two fixes):

| Bucket | ext-tune | nrl-ai | Lever |
|---|---:|---:|---|
| Table trigram already favours gold | 26.5% | 32.0% | Feature weights / combination |
| Exact trigram favours gold, table lost it (lossy count) | 4.4% | 4.9% | Exact counting |
| Only a 4-gram favours gold | 5.9% | 3.7% | 4-gram table |
| N-grams favour the error | 28.9% | 25.4% | Semantics, longer context |
| No n-gram evidence | 34.2% | 34.0% | More data, a model that generalises |

### 4.6 Search errors and global weights

Each wrong sentence was re-scored with the decoder's own score function (trigram,
restart prior, case evidence): the gold path against the chosen path.

| Gold | Wrong tokens | Model error (gold scores lower) | Gold outside top-10 candidates | Search error (state beam 20) |
|---|---:|---:|---:|---:|
| ext-tune | 2,479 | 90.1% | 9.8% | 0 |
| nrl-ai | 1,233 | 93.0% | 7.0% | 0 |
| dev | 1,366 | 83.2% | 16.7% | 0 |

The state beam loses nothing. A wider candidate beam would recover 1.2-2.3% of the
wrong tokens. Model-error margins are large: median 2.8-3.4 nats, and only 17-26%
of wrong sentences sit within 1 nat. Global weights can therefore flip only a small
share.

Sweep on ext-tune (`unk` scales the UNK penalty, `lt` weights the trigram against
the bigram score, `lu` adds a unigram emission):

| Setting | ext-tune |
|---|---:|
| base (4.5) | 94.02 |
| lu = 0.1 / 0.3 / -0.1 | 94.00 / 93.93 / 93.90 |
| conf_k = 300 / 3000 | 94.00 / 94.00 |
| unk = 0.5 / 0.6 / 0.7 / 0.8 / 1.2 | 93.45 / 94.12 / 94.23 / 94.13 / 93.99 |
| lt = 0.6 / 0.7 / 0.8 / 0.9 / 1.2 | 94.04 / 94.08 / 94.09 / 94.05 / 93.83 |
| **unk = 0.7, lt = 0.8** | **94.28** |
| same, + conf_k 300 / 3000, trigram_k 300 / 3000 | 94.26 / 94.26 / 94.26 / 94.17 |
| same, + case weights x1.5 / x0.7 | 94.27-94.28 / 94.25 |

The gain plateaus at unk = 0.7, lt = 0.8. Below 0.6 the UNK penalty collapses
(0.5: -0.57).

| Gold | Before (4.5) | After | Delta |
|---|---:|---:|---:|
| dev | 97.41% [97.23, 97.58] | 97.48% [97.31, 97.65] | +0.07 |
| test | 97.32% [97.12, 97.50] | 97.39% [97.20, 97.57] | +0.07 |
| external | 94.03% [93.71, 94.34] | 94.30% [93.99, 94.60] | +0.27 |
| nrl-ai | 93.67% [93.20, 94.11] | 93.85% [93.39, 94.28] | +0.18 |
| cased eval, `case="correct"` | 90.71% | 91.04% | +0.33 |

nrl-ai and dev were graded only; the weights were chosen on ext-tune. An interleaved
A/B in one process shows equal throughput (427 sentences/s each on a loaded
machine). Gates re-pinned: dev >= 97.31%, external >= 93.99%, nrl-ai >= 93.39%.
Further gains need lexicalised features (structured perceptron), a learned
model, or new narrative text (section 4.5 buckets).

### 4.7 Correction: external and nrl-ai overlap

The tuning set "external minus nrl-ai" removed only exact matches, 24 Tatoeba
sentences. nrl-ai `literary_800` is the UD-VTB test split in tokenised form
("Hà Nội , ..."), while external detokenises UD-VTB ("Hà Nội, ..."). Compared
without spaces and punctuation, 369 of external's 1,500 UD-VTB sentences are also in
`literary_800`: 393 shared sentences in total. Every setting in 4.4-4.6 was therefore
chosen on a set that held 393 nrl-ai sentences.

Re-checked on external minus all 393 (clean ext-tune, 2,607 sentences):

| Setting | Clean ext-tune |
|---|---:|
| trigram_k 300 / 1000 / 3000 (unk 1.0, w 1.0) | 94.30 / **94.50** / 94.45 |
| case evidence off / on (unk 1.0, w 1.0) | 94.17 / **94.50** |
| unk_scale 1.0 / 0.84 / 0.77 / 0.7 / 0.63 / 0.56 / 0.42 (w 0.8 where shown) | 94.50 / 94.66 / 94.71 / **94.74** / 94.74 / 94.53 (w 1.0) / 92.19 (w 1.0) |
| trigram_weight 0.7 / 0.8 / 0.9 / 1.0 (unk 0.7) | **94.74** / **94.74** / 94.70 / 94.68 |

Every shipped choice is still the best or tied on the clean set, so the overlap did
not drive them. nrl-ai numbers are reported as before, but external and nrl-ai are
not independent: a UD-VTB gain shows in both.

### 4.8 Goal check: >= 97% on every gold

Target: every gold at >= 97% token accuracy. dev (97.55) and test (97.44) meet it.
external and nrl-ai do not, and both reduce to one target, UD-VTB at about 96.9%:

| Gold | Now | Errors now | Errors allowed at 97% | Needed reduction |
|---|---:|---:|---:|---:|
| external UD-VTB (26,868 tokens) | 92.82% | 1,930 | about 830 | 57% |
| nrl-ai literary_800 = UD-VTB test (13,857) | 92.65% | 1,018 | about 430 | 58% |

Levers measured on clean ext-tune in this step:

| Lever | Clean ext-tune | Note |
|---|---:|---|
| shipped before this step | 94.74 | |
| attested-trigram bonus 0.5 (shipped) | 94.83 | 0.3-2.0 within 0.02 |
| candidate beam K=12 / 15 | 94.83 / 94.85 | K=15 costs 23% throughput (438 -> 336 sentences/s); not shipped |
| bonus 0.5 + K=15 / K=20 | 94.93 / 94.92 | |
| document-level majority-vote name cache | worse | +22 (UD-VTB) / +28 (literary) errors |

Error audit on literary (1,045 errors before the bonus):

- **Gold noise is low.** 8 gold forms have a corpus count below 50. No error differs from gold only by `i`/`y` or tone placement.
- **Names are a large share.** A random sample of 70 errors has about 28% story-character names (`Thọ`->`Thợ`, `Thu`->`Thủ`, `Hùng`->`Hưng`). The rest are content words that need wider context (`san [sát->sắt]`, `cay [đắng->đang]`).
- **The n-gram ceiling depends on how strictly it is counted.**
  - Loose: if any 2/3/4-gram window that favours gold counts as fixable, the ceiling is about 97.9%.
  - Strict: n-grams favour the error in every order for 32-34% of errors. Counting only trigram and 4-gram evidence leaves about 95.0-95.7% on literary.

Two independent reviews, one statistical-LM and one neural/benchmark, agree that
>= 97% on external and nrl-ai is **not reachable under the current constraints**: an
n-gram family over the current licensed text, a pure-Python runtime, and no
contamination of the eval data.

| Condition | Reviewer verdict | Expected UD-VTB |
|---|---|---|
| Current constraints, trained discriminative reranker | not reachable | 93.2-94.3 |
| Neural model (char or syllable Transformer, ONNX) on the same text | uncertain, leaning no | 94.9-96.4 |
| Plus licensed news text matching UD-VTB (VLSP treebank, news genre per UD metadata) | uncertain, plausible | 95.5-97.5 |

The published literary_800 scores (ViT5-base 89.97, 200 M model 89.40) are below
this system, so they are not a ceiling. Each relaxation needs a decision by the
owner:

- A new runtime dependency (`onnxruntime`), GPU training (1-3 A100-days), and 3-20x the current latency.
- Downloading and licensing news text, plus decontamination against UD-VTB.

## 5. Reproduce

The scripts ran from the session scratch directory. Their logic is described here so you can rebuild them:

| Measurement | Method |
|---|---|
| bigram leak probe | stream each `.tmp/corpus_v2/build-*/bi.tsv`; look up every word-word bigram of each gold; OOV %, count = 1 %, sources-only-in-2017 |
| decontamination | shipped `uni.tsv` and `bi.tsv.gz` minus the gold's own counts; drop bigrams < 2; copy case tables and `model.json` to `.tmp/decontam/`; `Model.load(.tmp/decontam)` |
| 6/8-gram overlap | case-folded NFC word n-grams of each out-of-domain line against every line of `wiki.txt`, `subtitles.txt`, `legal.txt` (≈ 7 min) |
| CIs | per-sentence (correct, total); 2,000 sentence-level bootstrap resamples, seed 1 |
| corpus hygiene | 1/1000 and 1/200 line samples for markup and diacritics; 10% sample of blake2b line hashes for duplicates |

## References

- Náplava, Straka, Straňák, Hajič. *Diacritics Restoration Using Neural Networks*. LREC 2018 (12-language dataset pipeline, includes Vietnamese).
- Náplava, Straka, Straková. *Diacritics Restoration using BERT with Analysis on Czech language*. 2021, arXiv 2105.11408 (44% of residual "errors" were variants or gold errors).
- Hucko, Lacko. *Diacritics Restoration Using Deep Neural Networks*. DISA 2018 (97% in-genre vs 76% cross-genre).
- Orife et al. *Improving Yorùbá Diacritic Restoration*. 2020, arXiv 2003.10564 (new public-domain modern-news eval set).
- Pham, Pham, Le-Hong. *On the use of MT-based approaches for Vietnamese diacritic restoration*. IALP 2017.
- Lee et al. *Deduplicating Training Data Makes Language Models Better*. ACL 2022.
- Gebru et al. *Datasheets for Datasets*. CACM 2021.
- Bender, Friedman. *Data Statements for NLP*. TACL 2018.
- Gorman, Bedrick. *We Need to Talk about Standard Splits*. ACL 2019.
- Dror, Baumer, Shlomov, Reichart. *The Hitchhiker's Guide to Testing Statistical Significance in NLP*. ACL 2018.
- Recht, Roelofs, Schmidt, Shankar. *Do ImageNet Classifiers Generalize to ImageNet?* ICML 2019.
