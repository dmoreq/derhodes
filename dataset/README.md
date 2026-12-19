# vndiacritics-holdout v1 (2026-12-19)

A Vietnamese diacritic-restoration benchmark: 6,000 sentences (110,037 tokens) from
three registers, taken from documents that the vndiacritics tables never saw. This
repository does not hold the text. It holds the recipe, the pinned sources and a
provenance index, so anyone can rebuild the dataset and check it sentence by sentence.

| Split | Register | Source | Sentences | Tokens | Documents |
|---|---|---|---:|---:|---:|
| dev | encyclopedic | Vietnamese Wikipedia | 1,000 | 20,003 | 824 |
| dev | official / legal | Vietnamese legal documents | 1,000 | 24,751 | 750 |
| dev | conversational | OpenSubtitles | 1,000 | 10,641 | 695 |
| test | encyclopedic | Vietnamese Wikipedia | 1,000 | 19,644 | 819 |
| test | official / legal | Vietnamese legal documents | 1,000 | 24,757 | 763 |
| test | conversational | OpenSubtitles | 1,000 | 10,241 | 706 |

Use dev for tuning. Grade test once per release. Do not train on either split.

## Sources

| Source | Version (pinned in `scripts/fetch_corpus.sh`) | License | Document id |
|---|---|---|---|
| Vietnamese Wikipedia | dump `20261001`, every 2nd article | CC BY-SA 3.0 | page title |
| `th1nhng0/vietnamese-legal-documents` | `content.parquet` | CC BY 4.0 | parquet `id` |
| OPUS OpenSubtitles v2024, en-vi, Vietnamese side | moses zip | ODC-BY 1.0 | `blockN`: lines `500·N` to `500·N+499` (the zip keeps no film ids) |

## How it was built

1. **Document split.** `scripts/split_docs.py` puts each document into one split by
   `blake2b(f"{source}:{doc_id}") mod 100`: buckets 0-1 are test, 2-3 are dev, the rest
   train. The vndiacritics tables count the train split only.
2. **Sentence filter.** `scripts/make_eval.py` keeps sentences of 6-40 tokens. A
   sentence holds only letters, digits and `, - / %`, at most 50% capitals, and at
   least 40% of tokens with a diacritic. At most 2 sentences come from one document,
   and only one sentence per template skeleton (bot-written stubs).
3. **Decontamination.** A candidate is dropped if the same sentence (NFC, case-folded,
   end punctuation removed) occurs anywhere in the train text:

   | Source | Dropped test / dev |
   |---|---|
   | wiki | 3.3% / 1.8% |
   | legal | 28.0% / 27.7% (statute boilerplate) |
   | subtitles | 4.9% / 6.1% |

4. **Order.** Candidates are ordered by a hash of the sentence, and the first 1,000
   per register are written.

The input condition is full accent stripping with case kept
(`vndiacritics.normalize.strip_accent_keep_case`). Grading is token accuracy,
case-insensitive, one sentence per line (`vndiacritics.eval.score`). The 95%
intervals are sentence-level bootstrap intervals (2,000 resamples, seed 1).

## Build and verify

```bash
./scripts/fetch_corpus.sh                       # sources, split, tables, golds
.venv/bin/python scripts/export_dataset.py --split-dir .tmp/corpus_v2/split
```

`export_dataset.py` writes `dataset/build/{dev,test}.jsonl` (gitignored). It then
checks every sentence against `dataset/index.jsonl` and fails on any difference.

Row format:

```json
{"id": "test-wiki-0000", "split": "test", "register": "encyclopedic", "source": "wiki",
 "doc_id": "Ân điển", "input": "An dien la mon qua ...", "target": "Ân điển là món quà ..."}
```

`index.jsonl` keeps `id`, `source`, `doc_id` and the first 16 hex digits of the
SHA-256 of `target`. It holds no sentence text.

A correct rebuild gives these SHA-256 values:

| File | SHA-256 |
|---|---|
| `vndiacritics/data/eval_dev.txt` | `587adeb4eee5a8ed34fbbcbbf2ffe130b5ebe371e8564653e8efb4b0115b2cde` |
| `vndiacritics/data/eval_test.txt` | `71b36195c2b59e835129ad0d5cbeddf28fabf61343d32b3114bf4e1f51194b7b` |
| `dataset/build/dev.jsonl` | `1e91d4acfa3bcae5733b9479c0493a855946ad6fac9ef01a38729d44ce2ecc22` |
| `dataset/build/test.jsonl` | `f0089b0cb33f3d9e7b1015572eb1dc5fb245e43af4fc5cdb871085efef2ddc4d` |

## Baselines

`bench/holdout_eval.py --split {dev,test} [--baseline identity|unigram]`. The unigram
baseline gives each syllable its most frequent accented form in the train-split
`uni.tsv`.

| System | dev | test |
|---|---:|---:|
| identity (input unchanged) | 17.26% [16.89, 17.65] | 17.31% [16.93, 17.69] |
| unigram, most frequent form | 74.86% [74.45, 75.26] | 74.78% [74.34, 75.22] |
| vndiacritics (bigram Viterbi, beam 10) | 95.57% [95.32, 95.80] | **95.52%** [95.27, 95.76] |

vndiacritics on test, per register:

| Register | Accuracy | Sentence accuracy |
|---|---:|---:|
| encyclopedic | 94.12% [93.66, 94.56] | 48.4% |
| official / legal | 97.49% [97.24, 97.73] | 62.0% |
| conversational | 93.47% [92.85, 94.07] | 59.4% |

## Overlap with public Vietnamese diacritic sets

The overlap was measured on 2026-12-19. Each cell gives the number of dev+test
sentences that match exactly, then the number that are near duplicates (≥ 50% of
their 6-grams in that set).

| Public set | Exact | Near duplicate |
|---|---:|---:|
| `nrl-ai/vn-diacritic-eval` (1,227 sentences) | 0 | 0 |
| Tatoeba, OPUS v2023-04-12 (24,445) | 0 | 2 |
| UD_Vietnamese-VTB r2.19 (3,323) | 0 | 0 |
| `Owennn298/vietnamese-diacritics-restoration` (13,093) | 0 | 1 |

For source shift, grade the external gold as well
(`scripts/make_external_eval.py`, `bench/holdout_eval.py --split external`):
92.02% [91.65, 92.37].

## Known limits

- **Not hand-checked.** The gold is source text as written. Source typos stay in.
- **Training-data overlap for other systems.** The encyclopedic register comes from
  Wikipedia. Models trained on Wikipedia (Náplava et al. 2018,
  `nrl-ai/vn-diacritic-train`) may have seen these pages. State this when you compare
  them.
- **Subtitle blocks** can cut a film in two, so names from one film can occur on both
  sides of the split.
- **No news register.** No licensed news source exists in the mixture.
- **One input condition.** Only full stripping is covered; partial marks and typed
  noise are not.

## License and attribution

The index, the scripts and this card are under the repository's MIT license. A rebuilt
copy of the text keeps the license of its source:

- Wikipedia: CC BY-SA 3.0. Attribute the Wikipedia contributors.
- Legal documents: CC BY 4.0.
- OpenSubtitles via OPUS: ODC-BY 1.0. Attribute OPUS (Lison and Tiedemann 2016) and
  OpenSubtitles.org.

If you redistribute a rebuilt copy as a whole, use CC BY-SA 4.0, the most restrictive
of the three. Do not redistribute the conversational part without checking the
subtitle terms.
