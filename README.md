<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/dmoreq/derhodes/main/assets/brand/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/dmoreq/derhodes/main/assets/brand/hero-light.svg">
    <img src="https://raw.githubusercontent.com/dmoreq/derhodes/main/assets/brand/hero-light.png" width="800" alt="deRhodes: Vietnamese diacritic restoration">
  </picture>
</h1>

**English** · [Tiếng Việt](https://github.com/dmoreq/derhodes/blob/main/README.vi.md)

[![CI](https://github.com/dmoreq/derhodes/actions/workflows/ci.yml/badge.svg)](https://github.com/dmoreq/derhodes/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fdmoreq%2Fderhodes%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=blue)](https://github.com/dmoreq/derhodes/blob/main/CHANGELOG.md)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fdmoreq%2Fderhodes%2Fmain%2Fpyproject.toml)](https://github.com/dmoreq/derhodes/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/dmoreq/derhodes/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

</div>

deRhodes restores diacritics in Vietnamese text typed without them: `toi yeu viet nam` becomes `tôi yêu việt nam`. It is a pure-Python n-gram decoder that runs on a CPU and depends only on `marisa-trie`. On 3,000 held-out sentences it restores 97.44% of tokens correctly (95% CI 97.26 to 97.62).

- **Few requirements.** No GPU, no neural framework, one dependency.
- **Layout-preserving.** Whitespace, punctuation, numbers and URLs pass through unchanged.
- **Optional truecasing.** `case="correct"` also restores capital letters.
- **Reproducible.** Data sources, splits and evaluation files are pinned by version and SHA-256.

The name honours Alexandre de Rhodes (Đắc Lộ), whose 1651 dictionary helped establish the Latin-based Vietnamese script, building on work by Francisco de Pina, Gaspar do Amaral and others. The package was previously called `vndiacritics`.

## Installation

deRhodes needs Python 3.11 or later and a corpus of n-gram tables. The corpus is not distributed, so build it once from a clone:

```bash
git clone https://github.com/dmoreq/derhodes && cd derhodes
python -m venv .venv && source .venv/bin/activate
pip install -e .
./scripts/fetch_corpus.sh
```

The build downloads about 3 GB, needs up to 14 GB of temporary disk space, and takes 40 minutes or longer. It also requires `curl`, `unzip` and [`uv`](https://docs.astral.sh/uv/). The PyPI wheel (`pip install derhodes`) contains the code only; pass it the path of a corpus built this way.

## Quick start

```python
from derhodes import Model

model = Model.load()  # or Model.load("/path/to/derhodes/data")

model.restore("toi yeu viet nam")  # 'tôi yêu việt nam'
model.restore("Hop dong so 02/HD/2025")  # 'Hợp đồng số 02/HD/2025'
model.restore("toi yeu viet nam", case="correct")  # 'Tôi yêu Việt Nam'
```

```bash
echo "co dau mac ao trang" | derhodes              # cô dâu mặc áo trắng
```

Marks already present in the input are ignored and decided again. See the [usage guide](https://github.com/dmoreq/derhodes/blob/main/docs/USAGE.md) before you process partly accented text.

## Results

Strict token accuracy, case-insensitive, with no skipped sentences. Brackets give 95% sentence-level bootstrap intervals.

| Evaluation set | Sentences | Tokens | Accuracy | Role |
|---|---:|---:|---:|---|
| `test`: Wikipedia, legal, subtitles | 3,000 | 54,661 | **97.44%** [97.26, 97.62] | Held-out documents, report only |
| `nrl`: [`nrl-ai/vn-diacritic-eval`](https://huggingface.co/datasets/nrl-ai/vn-diacritic-eval) | 1,227 | 19,534 | **93.96%** [93.50, 94.39] | Public benchmark |
| `external`: Tatoeba, UD-VTB | 3,000 | 41,669 | 94.39% [94.08, 94.69] | Unseen sources; partly used for tuning |

Accuracy depends on the type of text. On `test` it is 98.67% for legal text, 96.62% for Wikipedia and 96.05% for subtitles. On news and narrative prose from UD-VTB it falls to 92.82%.

The shipped configuration processed a median of 383 sentences/s (range 344 to 418) on an Apple M3, in one process with 1.2 GB of memory. Loading took 7.2 s.

[EVALUATION.md](https://github.com/dmoreq/derhodes/blob/main/docs/EVALUATION.md) gives the protocol, ablations, a comparison with public neural models, and the threats to validity.

### Neural extensions (research only)

The `experiments/` directory studies compact neural models combined with the n-gram decoder. The models are not part of the package, and their weights are not distributed.

| Configuration | Neural size | `test` | `external` | `nrl` |
|---|---:|---:|---:|---:|
| deRhodes 0.4.0 (shipped) | none | 97.44% | 94.39% | 93.96% |
| Tagger only (Option 5) | 83.0 MB | 98.41% | 96.99% | 96.52% |
| Quantized tagger and language models (8a-Compact) | 69.8 MB | 98.64% | 97.45% | 97.10% |
| Five-model ensemble (Stage 3) | 667.0 MB | 98.76% | 97.65% | 97.16% |

See the [restoration study](https://github.com/dmoreq/derhodes/blob/main/docs/reports/2026-12-22-vietnamese-diacritic-restoration-study.md) and the [efficiency analysis](https://github.com/dmoreq/derhodes/blob/main/docs/reports/2026-12-22-deployment-and-efficiency-analysis.md).

## Method

For each syllable, deRhodes looks up every accented form seen in the corpus. A second-order Viterbi search then selects the most probable sequence. Trigram, bigram and unigram counts are interpolated, so the decoder falls back to shorter contexts where evidence is thin. A capital letter inside a sentence adds evidence for proper names. [METHOD.md](https://github.com/dmoreq/derhodes/blob/main/docs/METHOD.md) gives the scoring functions and all parameters.

## Limitations

- **Names.** Names that are also common words are often wrong: `Tom` can become `Tôm`, and `Thư` can become `Thủ`.
- **Short inputs.** With little context the most frequent reading wins: `chao ban` becomes `chào bán`, not `chào bạn`.
- **Existing marks.** The decoder overwrites marks that are already correct.
- **Memory.** The tables use about 1.2 GB, and about 2.4 GB after the first `case="correct"` call.
- **High-stakes text.** Review the output for legal, medical and financial documents, where one wrong mark can change the meaning.

## Documentation

| Document | Content |
|---|---|
| [Usage guide](https://github.com/dmoreq/derhodes/blob/main/docs/USAGE.md) | API, command line, behaviour and known errors |
| [Method](https://github.com/dmoreq/derhodes/blob/main/docs/METHOD.md) | Decoder, smoothing, truecaser and parameters |
| [Evaluation](https://github.com/dmoreq/derhodes/blob/main/docs/EVALUATION.md) | Data sets, protocol, results and threats to validity |
| [Data sources](https://github.com/dmoreq/derhodes/blob/main/CORPORA.md) | Sources, licenses, splits and checksums |
| [Benchmark dataset](https://github.com/dmoreq/derhodes/blob/main/dataset/README.md) | Dataset card for `vndiacritics-holdout` v1.1 |
| [Reports](https://github.com/dmoreq/derhodes/blob/main/docs/README.md) | Research reports and archive |
| [Contributing](https://github.com/dmoreq/derhodes/blob/main/CONTRIBUTING.md) | Development setup and rules |

## Reproducibility

After the corpus build:

```bash
pip install -e ".[dev]"
pytest -q                                        # unit tests and accuracy gates
python bench/holdout_eval.py --split test        # one grading per release
python bench/holdout_eval.py --split external
python bench/holdout_eval.py --split nrl
python bench/cased_eval.py                       # case="correct"
```

Recorded outputs are in [bench/](https://github.com/dmoreq/derhodes/tree/main/bench) and [results/](https://github.com/dmoreq/derhodes/blob/main/results/README.md).

## Citation

If you use deRhodes in your research, cite it with the metadata in [CITATION.cff](https://github.com/dmoreq/derhodes/blob/main/CITATION.cff):

```bibtex
@software{derhodes,
  author  = {Doan, Quy},
  title   = {{deRhodes}: Vietnamese diacritic restoration},
  version = {0.4.0},
  year    = {2026},
  url     = {https://github.com/dmoreq/derhodes}
}
```

## License

The code is released under the [MIT License](https://github.com/dmoreq/derhodes/blob/main/LICENSE). The corpus is built locally from third-party sources and is never redistributed. One of them, a set of 2017 news n-gram tables, has no stated license. Check [CORPORA.md](https://github.com/dmoreq/derhodes/blob/main/CORPORA.md) before you share tables built with it.
