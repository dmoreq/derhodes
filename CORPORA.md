# CORPORA.md — data sources

The shipped corpus (built into `vndiacritics/data/` by
`scripts/fetch_corpus.sh`) is a register-balanced, cased mixture. No source is
committed or redistributed: everything is downloaded into `.tmp/` at setup and
rebuilt into tables. Update this file whenever a pinned URL or hash changes.

| Source | Role | Register | License | Pinned access |
|---|---|---|---|---|
| 2017 news 1-/2-gram tables via `tienthanhdhcn/Vietnamese-Accent-Prediction` @ `290ad7dd` | mixture component (news-register mass); its upstream test set is no longer used (inside the tables, no license) | news | **no LICENSE upstream** — fetched at build time, never shipped | git history of the pinned clone; SHA-256 verified by the fetch script |
| Wikipedia vi dump `20261001`, every 2nd article (~200M tokens) | mixture | encyclopedic, cased | **CC BY-SA 3.0** | `https://dumps.wikimedia.org/viwiki/20261001/viwiki-20261001-pages-articles-multistream.xml.bz2` (SHA-256 in `.tmp/corpus_v2/manifest.sha256` after fetch) |
| OPUS OpenSubtitles v2024 en-vi, Vietnamese side (credit-filtered, ~250M tokens) | mixture | conversational, cased | **ODC-BY 1.0** | `https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/moses/en-vi.txt.zip` |
| `th1nhng0/vietnamese-legal-documents` `content.parquet` | mixture | official/legal, cased | **CC BY 4.0** | `https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents/resolve/main/data/content.parquet` |
| `duyet/vietnamese-namedb` (boy.txt/girl.txt) | truecaser gazetteer | person names | **MIT** | `https://raw.githubusercontent.com/duyet/vietnamese-namedb/master/` |
| GeoNames VN | truecaser gazetteer | place names | **CC BY 4.0** | `https://download.geonames.org/export/dump/VN.zip` |

History: through v0.2.x the 2017 news tables were also the standalone default
corpus (built by the former `recover_data.sh`). v0.3.0 removed that runtime
role; the tables survive only as the mixture component above. See
[docs/reports/2026-10-26-single-corpus.md](docs/reports/2026-10-26-single-corpus.md).

## License notes

- **CC BY-SA 3.0 (Wikipedia)**: derived n-gram tables are built at setup and
  never redistributed as a dataset, so share-alike does not attach to this
  repository's code. Attribution to Wikipedia contributors is recorded here.
- **ODC-BY (OpenSubtitles)**: attribution required, no share-alike. Extracts
  are subtitle text; upstream attribution is to OPUS and OpenSubtitles.
- **CC BY 4.0 (legal docs, GeoNames)**: attribution in this file satisfies the
  terms for non-redistributing use.
- Deliberately EXCLUDED: `tmnam20/Vietnamese-News` (license unstated),
  VOZ-HSD / ViHSD / ViCTSD / UIT-VSFC / ViLexNorm (research-only or NC),
  OSCAR (gated). None may be added without a license check.

## Train / dev / test split

Since 2026-12-19 every licensed source is split by DOCUMENT before counting
(`scripts/split_docs.py`): bucket = blake2b(`source:doc_id`) mod 100; 0-1 test,
2-3 dev, the rest train. The tables are built from the train part only.

| Source | Document id | Train docs | Dev docs | Test docs |
|---|---|---:|---:|---:|
| Wikipedia | page title (marker line from `extract_wiki_text.py`) | 626,499 | 13,105 | 13,026 |
| Legal | parquet `id` (marker line from `extract_legal_text.py`) | 164,046 | 3,342 | 3,436 |
| OpenSubtitles | none in the moses zip: blocks of 500 consecutive lines | 57,424 | 1,197 | 1,198 |
| 2017 news tables | none (no raw text) | all | - | - |

`scripts/make_eval.py` samples the golds `eval_dev.txt` and `eval_test.txt`
(1,000 sentences per register) from the held-out documents: at most 2 per
document, strict cleanliness filter, one sentence per template, and every
sentence that also occurs in the train text is dropped, as is every sentence listed
in `dataset/exclude.tsv` (3 near duplicates of public sets, by key hash, no text;
the next candidate takes each place). Counts and SHA-256 are in
`vndiacritics/data/eval_manifest.json`. The golds hold source text, so they are
never committed. Tune on dev; report test. A rebuild from the pinned sources
must reproduce these SHA-256 values:

| File | Sentences | Tokens | SHA-256 |
|---|---:|---:|---|
| `eval_dev.txt` | 3,000 | 55,399 | `e286a3565eeac2fa885571f4969648a5103e2bd82a7f720291138227a629674f` |
| `eval_test.txt` | 3,000 | 54,661 | `4ae14a928ed6f70fd7556acb3e0fbdf9582b17b6fb73f30c055d5cbc4019b46f` |

The two golds form the **vndiacritics-holdout v1.1** dataset; its card, provenance
index (`dataset/index.jsonl`: document id and sentence hash, no text) and
export script are described in [dataset/README.md](dataset/README.md).

Sentences dropped because they also occur in the train text: wiki 3.3% / 1.8%,
legal 28.0% / 27.7% (statute boilerplate), subtitles 4.9% / 6.1% (test / dev).

Known limits: subtitle blocks can cut a film in two, so names of one film can sit
on both sides; the 2017 news tables cannot be split, which is why their upstream
test set was removed (docs/reports/2026-12-19-data-and-test-review.md).

## External gold

`scripts/make_external_eval.py` (run by `fetch_corpus.sh`) builds
`eval_external.txt` from two sources the tables never used, and `eval_nrl.txt`:
`nrl-ai/vn-diacritic-eval` as published, for comparison with public models. Files are pinned by
URL and SHA-256 in the script; the gold is never committed.

| Source | Version | License | Register | Raw | Eligible, unique | Dropped (in train) | Written |
|---|---|---|---|---:|---:|---:|---:|
| Tatoeba, Vietnamese side | OPUS `v2023-04-12/mono/vi.txt.gz` | CC BY 2.0 FR | conversational | 24,445 | 19,279 | 664 (3.4%) | 1,500 |
| UD_Vietnamese-VTB, `# text` lines detokenised | tag `r2.19` (`4216d3ae`) | CC BY-SA 4.0 | news / narrative | 3,323 | 2,183 | 2 | 1,500 |

| File | Sentences | Tokens | SHA-256 |
|---|---:|---:|---|
| `eval_external.txt` | 3,000 | 41,669 | `02436df31d590c9a304ffe9bf977d65453a17790a4c43e5996eec377a6a29ea1` |
| `eval_nrl.txt` | 1,227 | 19,534 | `1479cb421f7031ecf8d98e38c2422e6dd3bf89dabff36e722c72aa06d1a5d2a0` |

`eval_nrl.txt` keeps all four splits of `nrl-ai/vn-diacritic-eval` @ `dded1e09`
(CC BY-SA 4.0) unfiltered: `business_55` (nom-vn's CC0 set, formerly
`bench/data/diacritic_eval_v0.txt`), `formal_72` (UDHR), `conversational_300`
(Tatoeba) and `literary_800` (the UD-VTB test split, tokenised). 18 of its
sentences also occur in the train text (formal 1, conversational 12, literary 5);
they stay, so numbers compare with the published ones.

Known limits: the gold is not hand-checked. Tatoeba holds volunteer typos that are
real words (`đả` for `đã`); UD-VTB writes a few `đ` as `ð` (U+00F0). Both sources are
small: UD-VTB has 2,183 clean sentences in all, so it cannot grow.

## Build profile

Default profile **lite** discards singleton bigrams and singleton
cased-bigrams after merging (`--min-count bi.tsv=2 case_bi.tsv=2`): trie
240 MB -> 43 MB with no measured accuracy cost on any gold corpus.
`./scripts/fetch_corpus.sh --profile full` keeps every row.

The trigram table (`tri.trie`, `scripts/build_trigrams.py`) is counted on the
same train split of the three licensed sources, so it adds no source and no
license. The 2017 tables have no raw text and contribute no trigrams. Rows below
count 2 are dropped (min-count 5 costs 0.31 points on external); counting drops
count-1 rows whenever its dict passes 25 M entries, as the bigram build does.

## Determinism

Wikipedia sampling takes articles by dump order (`--every 2`), so a rebuild
of the same dump yields byte-identical text. The split depends only on the
document id, so it is stable across rebuilds. Subtitle and legal extracts are
unsampled (filters only). All extraction scripts are deterministic: same
inputs, same output bytes.

## Research Corpus (`v4` / `lm_data`, Dec 2026 — not shipped)

The neural experiments in `experiments/` use a larger, strictly decontaminated
research mixture (`8,502,593` sentences / `237.1M` tokens, built by
`experiments/neural/prep_lm_data.py`). It is **never** built by default
`scripts/fetch_corpus.sh` and never redistributed.

| Source | Share | Role | License & Attribution |
| :--- | ---: | :--- | :--- |
| FineWeb-2 (`vie_Latn`) | 42.3% (`3.60M`) | General web text | **ODC-By 1.0**; subject to Common Crawl Terms of Use |
| VOA Tiếng Việt (`scripts/extract_voa_text.py`) | 23.3% (`1.98M`) | News prose | Public broadcast text, fetched into `.tmp/mot/` only |
| OPUS OpenSubtitles v2024 en-vi | 17.6% (`1.50M`) | Conversational | **ODC-BY 1.0** (same pinned source above) |
| `th1nhng0/vietnamese-legal-documents` | 11.8% (`1.00M`) | Official / legal | **CC BY 4.0** (same pinned source above) |
| Wikipedia vi `20261001` | 5.0% (`0.42M`) | Encyclopedic | **CC BY-SA 3.0** (same pinned source above) |

All four evaluation sets (`dev`, `test`, `external`, `nrl`) are excluded via
exact sentence keys (`9,828`) and 8-word run decontamination (`94,964` runs,
`excl_all.npz`), dropping `433,138` overlapping sentences and `416,743`
duplicates.
