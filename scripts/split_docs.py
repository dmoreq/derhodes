"""Split an extracted corpus into train / dev / test by DOCUMENT, before counting.

Lines of one document share names and formulas, so a line-level split leaks the
test into the tables. Each document goes to one split by a hash of
(source, document id): bucket = blake2b(f"{source}:{id}") mod 100; buckets 0-1
are test, 2-3 are dev, the rest train. The rule depends only on the id, so a
rebuild, or a newer dump of the same source, puts a document in the same split.

Document boundaries come from marker lines, DOC_MARK + id, written by the
extractors (scripts/extract_wiki_text.py, scripts/extract_legal_text.py).
A source without ids (the OPUS moses zip of OpenSubtitles keeps no film ids)
uses --block-lines N: consecutive blocks of N lines act as documents. Lines are
in film order, so a block is a run of dialogue from one or two films.

Outputs (into --outdir): SOURCE.train.txt without markers (the input of
scripts/build_corpus.py), SOURCE.dev.txt and SOURCE.test.txt with markers kept
(scripts/make_eval.py samples from them per document).

Usage:
  python scripts/split_docs.py wiki.docs.txt --source wiki --outdir split/
  python scripts/split_docs.py subtitles.txt --source subtitles --block-lines 1000 --outdir split/
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

DOC_MARK = "\x1e"  # ASCII record separator; never part of extracted text
TEST_BUCKETS = 2  # 0-1 -> test
DEV_BUCKETS = 2  # 2-3 -> dev
SPLITS = ("train", "dev", "test")


def assign(source: str, doc_id: str) -> str:
    """Return the split of one document. Pure: same (source, id), same split."""
    digest = hashlib.blake2b(f"{source}:{doc_id}".encode(), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % 100
    if bucket < TEST_BUCKETS:
        return "test"
    if bucket < TEST_BUCKETS + DEV_BUCKETS:
        return "dev"
    return "train"


def _doc_starts(fh, block_lines: int):
    """Yield (doc_id, line, is_marker); doc_id is None except where a document opens.

    A marker line carries its id and is not text. Block mode opens a new
    document every block_lines text lines.
    """
    for n, line in enumerate(fh):  # file iteration splits on "\n" only, never on DOC_MARK
        if block_lines:
            yield (f"block{n // block_lines}" if n % block_lines == 0 else None), line, False
        elif line.startswith(DOC_MARK):
            yield line[1:].rstrip("\n"), line, True
        else:
            yield None, line, False


def split_file(src: Path, source: str, outdir: Path, block_lines: int = 0) -> dict:
    """Write SOURCE.{train,dev,test}.txt; return document and line counts per split."""
    outdir.mkdir(parents=True, exist_ok=True)
    docs, lines = Counter(), Counter()
    split = "train"
    with ExitStack() as stack:
        outs = {
            s: stack.enter_context(open(outdir / f"{source}.{s}.txt", "w", encoding="utf-8"))
            for s in SPLITS
        }
        fh = stack.enter_context(open(src, encoding="utf-8", errors="replace"))
        for doc_id, line, is_marker in _doc_starts(fh, block_lines):
            if doc_id is not None:
                split = assign(source, doc_id)
                docs[split] += 1
                if split != "train":  # markers stay in dev/test for per-document sampling
                    outs[split].write(f"{DOC_MARK}{doc_id}\n")
            if not is_marker:
                outs[split].write(line)
                lines[split] += 1
    return {"source": source, "docs": dict(docs), "lines": dict(lines)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("--source", required=True, help="source name, part of the hash key")
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--block-lines", type=int, default=0, help="documents = blocks of N lines")
    args = ap.parse_args(argv)
    print(split_file(args.src, args.source, args.outdir, args.block_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
