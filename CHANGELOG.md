# Changelog

All notable changes to `derhodes` are documented here.

## [0.4.0] - 2026-12-22

### Added
- deRhodes brand assets (`assets/brand/`) and README hero.
- Pruned trigram Viterbi decoder (`tri.trie`, `scripts/build_trigrams.py`) with configurable `trigram_k`, `trigram_weight`, `trigram_hit_bonus`, and `unk_scale`.
- Mid-sentence title-case evidence (`case.trie`) and unigram restart prior across unknown tokens.
- `vndiacritics-holdout v1.1` dataset recipe (`dataset/`), external evaluation (`Tatoeba` + `UD_Vietnamese-VTB`), and `nrl-ai/vn-diacritic-eval` grading harness.
- VOA text extraction helper (`scripts/extract_voa_text.py`).
- Organized reproducible research layer: `experiments/{neural,benchmarks}/`, canonical JSON snapshots in `results/2026-12-21_opt6_opt8/`, optional `[research]` dependency extra, `AGENTS.md`, `docs/README.md`.
- Synthesis reports: `2026-12-22-vietnamese-diacritic-restoration-study.md` and `2026-12-22-deployment-and-efficiency-analysis.md`.
- Exported `derhodes.__version__`.

### Changed
- Rewrote the documentation: new `docs/METHOD.md`, `docs/EVALUATION.md`, `README.vi.md` and `CITATION.cff`. `docs/USAGE.md` is now in English. The research reports, `METHOD.md` and `EVALUATION.md` now cite the published techniques they use. Reports from October 2026 moved to `docs/reports/archive/`.
- **Breaking:** renamed the package, import, and CLI from `vndiacritics` to `derhodes`, and the test variable `VNDIACRITICS_REQUIRE_CORPUS` to `DERHODES_REQUIRE_CORPUS`. No compatibility alias is provided. Move an existing corpus from `vndiacritics/data/` to `derhodes/data/`. The `vndiacritics-holdout` dataset keeps its name.
- Beam width raised `K=8 -> 10` with single old-style tone-placement normalization (`to_old_tone_style`).
- Re-pinned `tests/test_accuracy_gate.py` to strict token accuracy on `dev` (`97.55%`), `test` (`97.44%`), `external` (`94.39%`), and `nrl` (`93.96%`).
- Updated `CORPORA.md` with research-corpus provenance (VOA, FineWeb-2 `vie_Latn` ODC-By 1.0 + Common Crawl ToU).

### Fixed
- Documentation reported accuracy from before the final decoder settings, and stated that existing diacritics are preserved. They are decided again.

### Removed
- Unlicensed 2017 in-domain gold and duplicate local `diacritic_eval_v0.txt` (now graded from pinned `nrl-ai/vn-diacritic-eval`).

## [0.3.1] - 2026-12-19
- Added GitHub Actions test CI (Python 3.11–3.13) and PyPI trusted-publishing release workflow.

## [0.3.0] - 2026-10-26
- Unified register-balanced corpus mixture (`Wikipedia` + `OpenSubtitles` + `Legal` + 2017 news tables); removed standalone v1 runtime role.

## [0.2.1] - 2026-10-25
- Compressed rebuild TSVs (`bi.tsv.gz`) with transparent gzip loading and fixed fetch script defaults.
