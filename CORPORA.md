# Data sources

This file lists every data source of deRhodes, with its version, license and checksum. No source text or derived table is committed or redistributed. [`scripts/fetch_corpus.sh`](scripts/fetch_corpus.sh) downloads the sources into `.tmp/` and builds the tables in `derhodes/data/`.

Update this file whenever a pinned URL or checksum changes.

## 1. Sources of the shipped configuration

| Source | Role | Register | License | Pinned access |
|---|---|---|---|---|
| 2017 news n-gram tables, from [`tienthanhdhcn/Vietnamese-Accent-Prediction`](https://github.com/tienthanhdhcn/Vietnamese-Accent-Prediction) @ `290ad7dd` | mixture | news | **none stated** | git history at the pinned commit; SHA-256 checked by the build script |
| Wikipedia vi dump `20261001`, every 2nd article (~200M tokens) | mixture | encyclopedic, cased | **CC BY-SA 3.0** | `https://dumps.wikimedia.org/viwiki/20261001/viwiki-20261001-pages-articles-multistream.xml.bz2` (SHA-256 in `.tmp/corpus_v2/manifest.sha256` after fetch) |
| OPUS OpenSubtitles v2024 en-vi, Vietnamese side (credit-filtered, ~250M tokens) | mixture | conversational, cased | **ODC-BY 1.0** | `https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/moses/en-vi.txt.zip` |
| `th1nhng0/vietnamese-legal-documents` `content.parquet` | mixture | official/legal, cased | **CC BY 4.0** | `https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents/resolve/main/data/content.parquet` |
| `duyet/vietnamese-namedb` (boy.txt/girl.txt) | truecaser gazetteer | person names | **MIT** | `https://raw.githubusercontent.com/duyet/vietnamese-namedb/master/` |
| GeoNames VN | truecaser gazetteer | place names | **CC BY 4.0** | `https://download.geonames.org/export/dump/VN.zip` |

## 2. License notes

- **2017 news n-gram tables.** The source states no license, so no permission to redistribute can be assumed. The build downloads the tables to the user's machine. Do not publish tables that include them without checking the legal position. They supply 35.4% of the tokens in the mixture ([inventory](docs/reports/2026-12-19-data-and-test-review.md)).
- **Wikipedia, CC BY-SA 3.0.** The tables are built locally and not redistributed. Attribution: the contributors to Vietnamese Wikipedia.
- **OpenSubtitles, ODC-BY 1.0.** Attribution: OPUS and OpenSubtitles.
- **Legal documents and GeoNames, CC BY 4.0.** Attribution is given in the table above.

These sources were considered and excluded. Do not add them without a license check:

| Source | Reason |
|---|---|
| `tmnam20/Vietnamese-News` | No license stated |
| VOZ-HSD, ViHSD, ViCTSD, UIT-VSFC, ViLexNorm | Research-only or non-commercial terms |
| OSCAR | Gated access |

## 3. Training, development and test split

Each licensed source is split by document before counting ([`scripts/split_docs.py`](scripts/split_docs.py)). The document identifier is hashed with blake2b into 100 buckets: 0-1 form the test split, 2-3 the development split, and the rest the training split. The tables use the training split only.

| Source | Document id | Train docs | Dev docs | Test docs |
|---|---|---:|---:|---:|
| Wikipedia | page title (marker line from `extract_wiki_text.py`) | 626,499 | 13,105 | 13,026 |
| Legal | parquet `id` (marker line from `extract_legal_text.py`) | 164,046 | 3,342 | 3,436 |
| OpenSubtitles | none in the moses zip: blocks of 500 consecutive lines | 57,424 | 1,197 | 1,198 |
| 2017 news n-gram tables | none (no raw text) | all | - | - |

[`scripts/make_eval.py`](scripts/make_eval.py) samples 1,000 sentences per register for each of `eval_dev.txt` and `eval_test.txt`. It keeps at most two sentences per document and one sentence per template. It drops every sentence that also occurs in the training text, and those listed in `dataset/exclude.tsv`. A rebuild from the pinned sources must give these checksums:

| File | Sentences | Tokens | SHA-256 |
|---|---:|---:|---|
| `eval_dev.txt` | 3,000 | 55,399 | `e286a3565eeac2fa885571f4969648a5103e2bd82a7f720291138227a629674f` |
| `eval_test.txt` | 3,000 | 54,661 | `4ae14a928ed6f70fd7556acb3e0fbdf9582b17b6fb73f30c055d5cbc4019b46f` |

Share of candidate sentences dropped because they also occur in the training text:

| Source | Test | Development |
|---|---:|---:|
| Wikipedia | 3.3% | 1.8% |
| Legal documents | 28.0% | 27.7% |
| OpenSubtitles | 4.9% | 6.1% |

The two files form the `vndiacritics-holdout` v1.1 dataset, described in its [dataset card](dataset/README.md).

**Limits.** A subtitle block can divide a film, so names from one film can occur on both sides of the split. The 2017 news tables have no raw text and cannot be split.

## 4. External evaluation sets

[`scripts/make_external_eval.py`](scripts/make_external_eval.py) builds two further sets. The script pins each file by URL and SHA-256.

`eval_external.txt` comes from two sources that the tables do not use:

| Source | Version | License | Register | Raw | Eligible, unique | Dropped (in train) | Written |
|---|---|---|---|---:|---:|---:|---:|
| Tatoeba, Vietnamese side | OPUS `v2023-04-12/mono/vi.txt.gz` | CC BY 2.0 FR | conversational | 24,445 | 19,279 | 664 (3.4%) | 1,500 |
| UD_Vietnamese-VTB, `# text` lines detokenised | tag `r2.19` (`4216d3ae`) | CC BY-SA 4.0 | news / narrative | 3,323 | 2,183 | 2 | 1,500 |

`eval_nrl.txt` holds all four splits of `nrl-ai/vn-diacritic-eval` @ `dded1e09` (CC BY-SA 4.0) without filtering, so that results stay comparable with published ones:

| Split | Origin |
|---|---|
| `business_55` | nom-vn, CC0 |
| `formal_72` | Universal Declaration of Human Rights |
| `conversational_300` | Tatoeba |
| `literary_800` | UD-VTB test split, tokenized |

18 of its sentences also occur in the training text: 1 formal, 12 conversational and 5 literary. It shares 393 sentences with `eval_external.txt`.

| File | Sentences | Tokens | SHA-256 |
|---|---:|---:|---|
| `eval_external.txt` | 3,000 | 41,669 | `02436df31d590c9a304ffe9bf977d65453a17790a4c43e5996eec377a6a29ea1` |
| `eval_nrl.txt` | 1,227 | 19,534 | `1479cb421f7031ecf8d98e38c2422e6dd3bf89dabff36e722c72aa06d1a5d2a0` |

**Limits.** The reference text was not checked by hand. Tatoeba contains typing errors that are real words (`đả` for `đã`), and UD-VTB writes some `đ` as `ð` (U+00F0).

## 5. Build profile

The default profile, `lite`, drops bigrams and cased bigrams that occur once. This reduced the bigram trie from 240 MB to 43 MB without a measured loss of accuracy. `./scripts/fetch_corpus.sh --profile full` keeps every row.

The trigram table is counted on the training split of the three licensed sources. It drops rows with a count below 2; a minimum of 5 cost 0.31 points on the tuning set. During counting, entries with a count of 1 are dropped whenever the table exceeds 25 million entries, so counts of rare trigrams can be too low.

## 6. Determinism

The same inputs give the same output bytes. Wikipedia sampling takes every second article in dump order, and the split depends only on the document identifier.

## 7. Research corpus (not shipped)

The neural experiments use a separate, larger corpus of 8,502,593 sentences (237.1M tokens), built by [`experiments/neural/prep_lm_data.py`](experiments/neural/prep_lm_data.py). The default build does not create it, and it is never redistributed.

| Source | Share | Role | License |
| :--- | ---: | :--- | :--- |
| FineWeb-2 (`vie_Latn`) | 42.3% (`3.60M`) | General web text | **ODC-By 1.0**; subject to Common Crawl Terms of Use |
| VOA Tiếng Việt (`scripts/extract_voa_text.py`) | 23.3% (`1.98M`) | News prose | Public broadcast text, fetched into `.tmp/mot/` only |
| OPUS OpenSubtitles v2024 en-vi | 17.6% (`1.50M`) | Conversational | **ODC-BY 1.0** (same pinned source above) |
| `th1nhng0/vietnamese-legal-documents` | 11.8% (`1.00M`) | Official / legal | **CC BY 4.0** (same pinned source above) |
| Wikipedia vi `20261001` | 5.0% (`0.42M`) | Encyclopedic | **CC BY-SA 3.0** (same pinned source above) |

All four evaluation sets are excluded from it by 9,828 exact sentence keys and 94,964 runs of eight words. This dropped 433,138 overlapping sentences. A further 416,743 duplicates were removed.
