"""Compact on-disk bigram table.

Measured on the shipped corpus (5,553,699 bigrams): a Python dict costs about 660 MB
resident and 1.6 s to load. The same data in a marisa-trie costs 22 MB and loads in
about 0.3 s. The model is identical; only the container differs.

`size` and `total` are persisted in a sibling `.meta` file because summing 4.6M
values from a trie is slow, and stuffing sentinel keys into the trie collides with
real bigrams.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import marisa_trie


class BigramStore:
    __slots__ = ("_trie", "size", "total")

    def __init__(self, trie: marisa_trie.BytesTrie, size: int, total: int) -> None:
        self._trie = trie
        self.size = size
        self.total = total

    @staticmethod
    def _meta_path(path: Path) -> Path:
        return path.with_suffix(".meta.json")

    @classmethod
    def build(cls, counts: Mapping[str, int] | Iterable[tuple[str, int]], path: Path) -> None:
        """Write the trie and its sidecar. Accepts a dict or a stream of (key, count)
        pairs: the trigram table is too large to hold as a Python dict."""
        path.parent.mkdir(parents=True, exist_ok=True)
        items = counts.items() if isinstance(counts, Mapping) else counts
        meta = {"size": 0, "total": 0}

        def encoded():
            for k, v in items:
                meta["size"] += 1
                meta["total"] += v
                yield k, str(v).encode("ascii")

        trie = marisa_trie.BytesTrie(encoded())
        trie.save(str(path))
        # Trailing newline: pre-commit's end-of-file-fixer runs on the tracked
        # sidecar, so a rebuild must produce hook-clean bytes.
        cls._meta_path(path).write_text(json.dumps(meta) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BigramStore:
        trie = marisa_trie.BytesTrie()
        trie.load(str(path))
        meta = json.loads(cls._meta_path(path).read_text(encoding="utf-8"))
        return cls(trie, int(meta["size"]), int(meta["total"]))

    def get(self, key: str, default: int = 0) -> int:
        vals = self._trie.get(key)
        return int(vals[0]) if vals else default
