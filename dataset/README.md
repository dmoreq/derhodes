# vndiacritics-holdout v1.1 (2026-12-19)

A Vietnamese diacritic-restoration benchmark: 6,000 sentences (110,060 tokens) from
three registers, taken from documents that the deRhodes training split does not contain. This
repository does not hold the text. It holds the recipe, the pinned sources and a
provenance index, so anyone can rebuild the dataset and check it sentence by sentence.

| Split | Register | Source | Sentences | Tokens | Documents |
|---|---|---|---:|---:|---:|
| dev | encyclopedic | Vietnamese Wikipedia | 1,000 | 20,003 | 824 |
| dev | official / legal | Vietnamese legal documents | 1,000 | 24,751 | 750 |
| dev | conversational | OpenSubtitles | 1,000 | 10,645 | 695 |
| test | encyclopedic | Vietnamese Wikipedia | 1,000 | 19,663 | 819 |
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
   train. The deRhodes tables count the train split only, plus the 2017 news n-gram tables,
   which have no raw text and cannot be split ([CORPORA.md](../CORPORA.md)).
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

4. **Public-set exclusion.** `dataset/exclude.tsv` lists, by key hash and without
   text, the sentences that are near duplicates of public Vietnamese diacritic sets
   (≥ 50% of their word 6-grams, or the whole sentence, occur in the set). In v1.1 the
   list holds 3 sentences.
5. **Order.** Candidates are ordered by a hash of the sentence, and the first 1,000
   per register that survive steps 3-4 are written.

The input condition is full accent stripping with case kept
(`derhodes.normalize.strip_accent_keep_case`). Grading is token accuracy,
case-insensitive, one sentence per line (`derhodes.eval.score`). The 95%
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
| `derhodes/data/eval_dev.txt` | `e286a3565eeac2fa885571f4969648a5103e2bd82a7f720291138227a629674f` |
| `derhodes/data/eval_test.txt` | `4ae14a928ed6f70fd7556acb3e0fbdf9582b17b6fb73f30c055d5cbc4019b46f` |
| `dataset/build/dev.jsonl` | `3f6da2c64db7b065e60843501b2494cc8b677359a6b8ca539a97c9ca49c74a97` |
| `dataset/build/test.jsonl` | `041d28ef2b9d049c70d99cafae5b98d0820297ba138e3151ca11126cf31969af` |

## Baselines

`bench/holdout_eval.py --split {dev,test} [--baseline identity|unigram]`. The unigram
baseline gives each syllable its most frequent accented form in the train-split
`uni.tsv`. Each deRhodes row adds one component to the row above.

| System | dev | test |
|---|---:|---:|
| identity (input unchanged) | 17.26% [16.90, 17.64] | 17.30% [16.93, 17.70] |
| unigram, most frequent form | 74.85% [74.44, 75.27] | 74.77% [74.37, 75.22] |
| deRhodes, bigram decoder | 95.56% [95.32, 95.80] | 95.53% [95.28, 95.77] |
| + trigram table | 97.08% [96.87, 97.27] | 97.10% [96.89, 97.29] |
| + restart after unknown words, case evidence | 97.41% [97.23, 97.58] | 97.32% [97.12, 97.50] |
| + tuned penalty and trigram weight | 97.48% [97.31, 97.65] | 97.39% [97.20, 97.57] |
| + bonus for attested trigrams (shipped) | 97.55% [97.38, 97.72] | **97.44%** [97.26, 97.62] |

The shipped configuration on test, by register:

| Register | Accuracy | Sentence accuracy |
|---|---:|---:|
| encyclopedic | 96.62% [96.27, 96.96] | 64.4% |
| official / legal | 98.67% [98.48, 98.85] | 77.2% |
| conversational | 96.05% [95.57, 96.53] | 73.1% |

## Overlap with public Vietnamese diacritic sets

The overlap was measured on 2026-12-19. Each cell gives the number of dev+test
sentences that match exactly, then the number that are near duplicates (≥ 50% of
their 6-grams in that set). v1 had 3 near duplicates; v1.1 excludes them.

| Public set | v1 exact / near | v1.1 exact / near |
|---|---:|---:|
| `nrl-ai/vn-diacritic-eval` (1,227 sentences) | 0 / 0 | 0 / 0 |
| Tatoeba, OPUS v2023-04-12 (24,445) | 0 / 2 | 0 / 0 |
| UD_Vietnamese-VTB r2.19 (3,323) | 0 / 0 | 0 / 0 |
| `Owennn298/vietnamese-diacritics-restoration` (13,093) | 0 / 1 | 0 / 0 |

For source shift, grade the external set as well
(`scripts/make_external_eval.py`, `bench/holdout_eval.py --split external`). The shipped
configuration reaches 94.39% [94.08, 94.69]. Part of that set was used for tuning; see
[EVALUATION.md](../docs/EVALUATION.md#7-threats-to-validity).

## Known limits

- **Not hand-checked.** The gold is source text as written. Source typos stay in.
- **Training-data overlap for other systems.** The encyclopedic register comes from
  Wikipedia. Models trained on Wikipedia (Náplava et al. 2018,
  `nrl-ai/vn-diacritic-train`) may have seen these pages. State this when you compare
  them.
- **Subtitle blocks** can cut a film in two, so names from one film can occur on both
  sides of the split.
- **No news register.** The mixture has no licensed news source with raw text.
- **One input condition.** Only full stripping is covered; partial marks and typed
  noise are not.

## Versions

| Version | Change |
|---|---|
| v1 | first release: 6,000 sentences |
| v1.1 | 3 near duplicates of Tatoeba and Owennn replaced by the next candidates (`dataset/exclude.tsv`); test moves from 95.52% to 95.53% |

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
