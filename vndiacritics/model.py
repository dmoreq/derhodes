"""Assembles loaders, index, store and restorer into one importable object."""

from __future__ import annotations

import json
from pathlib import Path

from vndiacritics.data import DATA_DIR, load_bigram, load_unigram
from vndiacritics.index import CandidateIndex
from vndiacritics.restore import Restorer
from vndiacritics.store import BigramStore
from vndiacritics.truecase import Truecaser, build_case_store, load_case_tables


class Model:
    def __init__(self, restorer: Restorer) -> None:
        self._restorer = restorer

    @classmethod
    def load(cls, directory: Path | None = None) -> Model:
        d = Path(directory) if directory is not None else DATA_DIR
        # The corpus is not shipped in the wheel (it is rebuilt from git history).
        # Fail with the command that fixes it instead of a bare FileNotFoundError.
        if not (d / "uni.tsv").exists():
            raise FileNotFoundError(
                f"corpus not found at {d}. Build it with:  ./scripts/fetch_corpus.sh  "
                f"(or pass directory=... pointing at a corpus directory)"
            )
        unigram = load_unigram(d / "uni.tsv")
        trie_path = d / "bi.trie"
        # The trie and its metadata sidecar are one cache artifact: a trie without
        # its sidecar cannot answer size/total, so rebuilding both is cheaper than a
        # partial load. This covers a MISSING sidecar only -- not a stale or corrupt
        # one, which would need an atomic cache protocol. The rebuild source may be
        # the plain TSV or its gzip form (the recovery scripts keep the large TSVs
        # compressed once the trie is built).
        meta_path = trie_path.with_suffix(".meta.json")
        if not trie_path.exists() or not meta_path.exists():
            bi_source = next((s for s in (d / "bi.tsv", d / "bi.tsv.gz") if s.exists()), None)
            if bi_source is None:
                raise FileNotFoundError(
                    f"bigram table not found in {d} (expected bi.tsv or bi.tsv.gz); "
                    "run scripts/fetch_corpus.sh"
                )
            BigramStore.build(load_bigram(bi_source), trie_path)
        store = BigramStore.load(trie_path)
        # corpus-measured smoothing override: the auto-scaled bigram_conf_k is
        # calibrated for the 2017 corpus; a different corpus must carry its own
        # measured K in model.json (see docs/reports/2026-10-25-corpus-v2.md).
        conf_k: int | None = None
        settings: dict = {}
        model_json = d / "model.json"
        if model_json.exists():
            settings = json.loads(model_json.read_text(encoding="utf-8"))
            conf_k = int(settings["bigram_conf_k"])
        # Optional trigram table (scripts/build_trigrams.py). Absent, the
        # decoder stays first-order; trigram_k is measured per corpus like K.
        trigram = None
        tri_path = d / "tri.trie"
        if tri_path.exists() and tri_path.with_suffix(".meta.json").exists():
            trigram = BigramStore.load(tri_path)
        # Case statistics are optional: present in corpus v2 (case.tsv), absent
        # in the 2017 corpus. Built lazily on the first case="correct" call —
        # loading them costs seconds and gigabytes, and default-mode users
        # never pay it. case="correct" raises a helpful error without them.
        truecaser_factory = None
        case_evidence = None
        if (d / "case.tsv").exists():
            truecaser_factory = lambda: Truecaser(load_case_tables(d))
            case_evidence = _case_evidence(d)
        restorer = Restorer(
            unigram,
            CandidateIndex(unigram),
            store,
            bigram_conf_k=conf_k,
            truecaser_factory=truecaser_factory,
            trigram=trigram,
            trigram_k=int(settings.get("trigram_k", 1000)),
            case_evidence=case_evidence,
            # Measured with the trigram decoder only; the bigram decoder keeps
            # the reference values. model.json may override both.
            unk_scale=float(settings.get("unk_scale", 0.7 if trigram else 1.0)),
            trigram_weight=float(settings.get("trigram_weight", 0.8)),
            trigram_hit_bonus=float(settings.get("trigram_hit_bonus", 0.5)),
        )
        return cls(restorer)

    def restore(self, text: str, case: str = "preserve") -> str:
        return self._restorer.restore(text, case=case)


def _case_evidence(d: Path) -> BigramStore:
    """The decoder's case evidence: a compact trie over the truecaser's tables
    (about 1/20 of its dicts), built once like bi.trie."""
    path = d / "case.trie"
    if not path.exists() or not path.with_suffix(".meta.json").exists():
        build_case_store(d, path)
    return BigramStore.load(path)
