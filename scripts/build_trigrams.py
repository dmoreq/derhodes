"""Count pruned trigram tables for the second-order decoder.

Two steps, both streaming:

count  SOURCE.txt --outdir DIR
    Tokenizes exactly like scripts/build_corpus.py (fold, _core, the markup-line
    guard; a punctuation-only token keeps the chain) and rewrites every key to
    old-style tone placement, as scripts/merge_corpus.py does for the other
    tables. Writes, sorted by key:
      tri.tsv      "a b c" <TAB> count
      tri_ctx.tsv  "a b" <TAB> count   times (a b) was FOLLOWED by a token: the
                   trigram denominator, counted on the same text. bi.tsv cannot
                   serve: it also counts line-final pairs and includes the 2017
                   tables, which have no raw text and so no trigrams.
    Memory guard: when the trigram dict exceeds --prune-at entries, count-1
    entries are dropped (the rule build_corpus.py applies to bigrams). This
    undercounts rare trigrams spread thinly over a large file. Those trigrams sit
    near the --min-count cut anyway.

merge  DIR... --out DIR --min-count N
    k-way merges sorted per-source tables, sums counts, keeps trigrams with
    count >= N, and keeps a context row only if at least one of its trigrams
    survived. Writes tri.trie: one marisa trie that holds both 3-word trigram
    keys and 2-word context keys (word count tells them apart), plus the
    tri.meta.json sidecar that BigramStore.load reads.
"""

from __future__ import annotations

import argparse
import heapq
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_corpus import _core, fold

from vndiacritics.normalize import to_old_tone_style
from vndiacritics.store import BigramStore

_MEMO_MAX = 4_000_000


class TrigramCounter:
    def __init__(self, prune_at: int = 25_000_000) -> None:
        self.tri: Counter[str] = Counter()
        self.ctx: Counter[str] = Counter()
        self._prune_at = prune_at
        # raw token -> canonical key (or None). fold + tone rewrite dominate the
        # cost, and raw tokens repeat heavily, so memoize up to a bound.
        self._memo: dict[str, str | None] = {}

    def _key(self, raw: str) -> str | None:
        key = self._memo.get(raw, "")
        if key != "":
            return key
        core = _core(raw)
        key = fold(core) if core else None
        if key is not None:
            key = to_old_tone_style(key)
        if len(self._memo) < _MEMO_MAX:
            self._memo[raw] = key
        return key

    def add_line(self, line: str) -> None:
        if "<" in line and ">" in line:
            return
        a = b = None
        for raw in line.split():
            c = self._key(raw)
            if c is None:
                continue
            if a is not None:
                pair = a + " " + b
                self.ctx[pair] += 1
                self.tri[pair + " " + c] += 1
            a, b = b, c

    def maybe_prune(self) -> None:
        if len(self.tri) > self._prune_at:
            for k in [k for k, v in self.tri.items() if v == 1]:
                del self.tri[k]


def count(source: Path, outdir: Path, prune_at: int) -> None:
    tc = TrigramCounter(prune_at=prune_at)
    t0 = time.monotonic()
    last = t0
    with open(source, encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(fh, 1):
            tc.add_line(line)
            if n % 200_000 == 0:
                tc.maybe_prune()
                now = time.monotonic()
                if now - last >= 60:
                    pos = fh.buffer.tell() if hasattr(fh, "buffer") else 0
                    print(
                        f"{source.name}: {n:,} lines, {pos / 2**20:,.0f} MiB, "
                        f"tri={len(tc.tri):,} ctx={len(tc.ctx):,}, {now - t0:,.0f}s",
                        flush=True,
                    )
                    last = now
    outdir.mkdir(parents=True, exist_ok=True)
    for name, table in (("tri.tsv", tc.tri), ("tri_ctx.tsv", tc.ctx)):
        with open(outdir / name, "w", encoding="utf-8") as fh:
            fh.writelines(f"{k}\t{table[k]}\n" for k in sorted(table))
    print(f"tri={len(tc.tri):,} ctx={len(tc.ctx):,} -> {outdir} ({time.monotonic() - t0:,.0f}s)")


def _rows(path: Path) -> Iterator[tuple[str, int]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            key, _, n = line.rstrip("\n").rpartition("\t")
            yield key, int(n)


def _summed(paths: list[Path]) -> Iterator[tuple[str, int]]:
    """Sum counts of equal keys across sorted tables."""
    cur, total = None, 0
    for key, n in heapq.merge(*(_rows(p) for p in paths)):
        if key != cur:
            if cur is not None:
                yield cur, total
            cur, total = key, 0
        total += n
    if cur is not None:
        yield cur, total


def merge(inputs: list[Path], out: Path, min_count: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    kept_path = out / "tri.kept.tsv"
    contexts: set[str] = set()
    n_kept = 0
    with open(kept_path, "w", encoding="utf-8") as fh:
        for key, n in _summed([d / "tri.tsv" for d in inputs]):
            if n >= min_count:
                fh.write(f"{key}\t{n}\n")
                contexts.add(key.rsplit(" ", 1)[0])
                n_kept += 1

    def items() -> Iterator[tuple[str, int]]:
        yield from _rows(kept_path)
        for key, n in _summed([d / "tri_ctx.tsv" for d in inputs]):
            if key in contexts:
                yield key, n

    BigramStore.build(items(), out / "tri.trie")
    kept_path.unlink()
    print(f"trigrams={n_kept:,} contexts={len(contexts):,} -> {out / 'tri.trie'}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("source", type=Path)
    c.add_argument("--outdir", type=Path, required=True)
    c.add_argument("--prune-at", type=int, default=25_000_000)
    m = sub.add_parser("merge")
    m.add_argument("inputs", nargs="+", type=Path)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--min-count", type=int, default=3)
    args = ap.parse_args(argv)
    if args.cmd == "count":
        count(args.source, args.outdir, args.prune_at)
    else:
        merge(args.inputs, args.out, args.min_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
