"""Tests for scripts/build_trigrams.py (imported by path; not a package)."""

import importlib.util
import sys
from pathlib import Path

from vndiacritics.store import BigramStore

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))
_SPEC = importlib.util.spec_from_file_location(
    "build_trigrams", _ROOT / "scripts" / "build_trigrams.py"
)
bt = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bt)


def test_counts_follow_build_corpus_tokenization():
    tc = bt.TrigramCounter()
    tc.add_line("Hoà bình, độc lập - tự do.\n")
    # punctuation-only "-" keeps the chain; keys are folded and old-style toned
    assert tc.tri["hòa bình độc"] == 1
    assert tc.tri["độc lập tự"] == 1
    assert tc.ctx["hòa bình"] == 1
    # the last pair of a line has no follower, so it is not a context
    assert "tự do" not in tc.ctx
    tc.add_line("<ref> markup line </ref>\n")
    assert sum(tc.tri.values()) == 4  # 6 words -> 4 trigrams; markup line skipped


def test_prune_drops_singletons_only():
    tc = bt.TrigramCounter(prune_at=1)
    tc.add_line("a b c a b c\n")
    tc.maybe_prune()
    assert dict(tc.tri) == {"a b c": 2}


def test_merge_sums_sources_and_keeps_live_contexts(tmp_path):
    for name, text in (("x", "a b c\na b d\n"), ("y", "a b c\ne f g\n")):
        src = tmp_path / f"{name}.txt"
        src.write_text(text, encoding="utf-8")
        bt.count(src, tmp_path / name, prune_at=10)
    bt.merge([tmp_path / "x", tmp_path / "y"], tmp_path / "out", min_count=2)
    store = BigramStore.load(tmp_path / "out" / "tri.trie")
    assert store.get("a b c") == 2
    assert store.get("a b d") == 0  # below min-count
    assert store.get("a b") == 3  # context denominator counts every follower
    assert store.get("e f") == 0  # no surviving trigram: context dropped
    assert (store.size, store.total) == (2, 5)
    assert not (tmp_path / "out" / "tri.kept.tsv").exists()
