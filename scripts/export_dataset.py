"""Export the held-out golds as the vndiacritics-holdout dataset (dataset/README.md).

Reads eval_{dev,test}.txt (scripts/make_eval.py) and the held-out split files
(scripts/split_docs.py), finds the source document of every sentence, and writes:

- dataset/build/{dev,test}.jsonl: one row per sentence, `{"id", "split",
  "register", "source", "doc_id", "input", "target"}`. Holds source text, so
  it is gitignored and never committed.
- dataset/index.jsonl (only with --write-index): the committed provenance
  index, `{"id", "source", "doc_id", "sha256"}` per sentence (sha256 of the
  target, first 16 hex digits). No sentence text.

Without --write-index the rows are checked against the committed index; any
difference fails, so a rebuild from the pinned sources proves it is the same
dataset sentence by sentence.

Usage:
  python scripts/export_dataset.py --data vndiacritics/data --split-dir .tmp/corpus_v2/split
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_eval import DOC_MARK, REGISTERS, eligible, key, sentences

from vndiacritics.eval import read_registers
from vndiacritics.normalize import strip_accent_keep_case

SPLITS = ("dev", "test")
SOURCE_OF = {register: src for src, register in REGISTERS.items()}


def doc_ids(path: Path, wanted: set[str]) -> dict[str, str]:
    """Sentence key -> id of the first held-out document that contains it."""
    found: dict[str, str] = {}
    doc = ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(DOC_MARK):
                doc = line[1:].rstrip("\n")
                continue
            for s in sentences(unicodedata.normalize("NFC", line)):
                k = key(s)
                if k in wanted and k not in found and eligible(s):
                    found[k] = doc
    return found


def rows(data: Path, split_dir: Path, split: str) -> list[dict]:
    regs = read_registers((data / f"eval_{split}.txt").read_text(encoding="utf-8"))
    out = []
    for register, gold in regs.items():
        src = SOURCE_OF[register]
        docs = doc_ids(split_dir / f"{src}.{split}.txt", {key(s) for s in gold})
        missing = [s for s in gold if key(s) not in docs]
        if missing:
            raise SystemExit(f"{split}/{src}: {len(missing)} sentences without a document")
        for n, target in enumerate(gold):
            out.append(
                {
                    "id": f"{split}-{src}-{n:04d}",
                    "split": split,
                    "register": register,
                    "source": src,
                    "doc_id": docs[key(target)],
                    "input": strip_accent_keep_case(target),
                    "target": target,
                }
            )
    return out


def index_row(r: dict) -> dict:
    sha = hashlib.sha256(r["target"].encode()).hexdigest()[:16]
    return {"id": r["id"], "source": r["source"], "doc_id": r["doc_id"], "sha256": sha}


def _jsonl(items: list[dict]) -> str:
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "vndiacritics/data")
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "dataset/build")
    ap.add_argument("--index", type=Path, default=ROOT / "dataset/index.jsonl")
    ap.add_argument("--write-index", action="store_true")
    args = ap.parse_args(argv)

    all_rows = [r for split in SPLITS for r in rows(args.data, args.split_dir, split)]
    args.out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        (args.out / f"{split}.jsonl").write_text(
            _jsonl([r for r in all_rows if r["split"] == split]), encoding="utf-8"
        )
    index = _jsonl([index_row(r) for r in all_rows])
    if args.write_index:
        args.index.write_text(index, encoding="utf-8")
    elif index != args.index.read_text(encoding="utf-8"):
        old = set(args.index.read_text(encoding="utf-8").splitlines())
        diff = sum(line not in old for line in index.splitlines())
        raise SystemExit(f"{diff} of {len(all_rows)} sentences differ from {args.index}")
    print(
        f"{len(all_rows)} sentences -> {args.out}; index {'written' if args.write_index else 'verified'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
