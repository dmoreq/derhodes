"""Sample the dev and test gold sets from held-out documents, decontaminated.

Reads SOURCE.{dev,test,train}.txt written by scripts/split_docs.py. Per source
and split:

1. Cut each held-out line into sentences and keep the eligible ones (see
   `eligible`): 6-40 tokens, letters/digits/`, - / %` only, Vietnamese, not
   all caps. Strict on purpose: the gold must be clean text, not markup.
2. Keep at most --per-doc sentences per document, so one article cannot
   dominate (errors cluster by document).
3. Drop repeated templates ("X là một loài bướm đêm thuộc họ X.") by a
   skeleton key, across every source and split.
4. Order by a hash of the sentence and take 3 × --per-register candidates.
5. Stream every SOURCE.train.txt and drop each candidate that occurs there as
   a sentence (case-folded). The tables never saw the held-out documents,
   but the same sentence can sit in another document (subtitle versions,
   statute amendments, mirrored wiki text).
6. Drop the sentences listed in --exclude (dataset/exclude.tsv: near
   duplicates of public diacritic sets, by key hash), then write the first
   --per-register survivors per source.

Outputs (into --outdir; gitignored, never committed: the sentences are
Wikipedia CC BY-SA 3.0, legal CC BY 4.0, OpenSubtitles ODC-BY text):
eval_dev.txt, eval_test.txt (the `# === register: X ===` format, as
eval_external.txt) and eval_manifest.json (counts, SHA-256).

Usage:
  python scripts/make_eval.py --split-dir .tmp/corpus_v2/split --outdir vndiacritics/data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vndiacritics.normalize import strip_accent_keep_case

DOC_MARK = "\x1e"  # scripts/split_docs.py
REGISTERS = {"wiki": "encyclopedic", "legal": "official / legal", "subtitles": "conversational"}
_SENT_END = re.compile(r"(?<=[.!?…])\s+")
_ALLOWED = frozenset(" ,-/%")
_END = ".!?…"


def sentences(line: str) -> list[str]:
    """Sentences of one line; a leading dialogue dash ("- Vâng, ...") is dropped."""
    out = (s.strip().lstrip("-– ").strip() for s in _SENT_END.split(line.strip()))
    return [s for s in out if s]


def _is_vi(tok: str) -> bool:
    return strip_accent_keep_case(tok) != tok


def eligible(s: str) -> bool:
    """A clean, ordinary Vietnamese sentence: the only kind a gold may hold."""
    toks = s.split()
    if not 6 <= len(toks) <= 40 or max(len(t) for t in toks) > 20:
        return False
    body = s.rstrip(_END)
    if not all(ch.isalnum() or ch in _ALLOWED for ch in body) or "_" in body:
        return False
    letters = [ch for ch in body if ch.isalpha()]
    if sum(ch.isupper() for ch in letters) > 0.5 * len(letters):
        return False
    # Vietnamese, not English with a name in it: most syllables carry a mark.
    return sum(_is_vi(t) for t in toks) >= 0.4 * len(toks)


def skeleton(s: str) -> str:
    """Template key: digits and unmarked capitalised words (foreign names) -> X."""
    out = []
    for t in s.rstrip(_END).split():
        if any(ch.isdigit() for ch in t) or (t[0].isupper() and not _is_vi(t)):
            out.append("X")
        else:
            out.append(t.lower())
    return " ".join(out)


def key(s: str) -> str:
    """Contamination key: NFC, case-folded, end punctuation and extra spaces dropped."""
    return " ".join(unicodedata.normalize("NFC", s).lower().rstrip(_END).split())


def _h(s: str) -> bytes:
    return hashlib.blake2b(s.encode(), digest_size=8).digest()


def pool(path: Path, per_doc: int) -> tuple[list[str], int]:
    """Eligible sentences of a held-out file, at most per_doc per document."""
    out: list[str] = []
    doc: list[str] = []
    ndocs = 0

    def flush() -> None:
        out.extend(sorted(dict.fromkeys(doc), key=_h)[:per_doc])
        doc.clear()

    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(DOC_MARK):
                flush()
                ndocs += 1
                continue
            doc.extend(s for s in sentences(unicodedata.normalize("NFC", line)) if eligible(s))
    flush()
    return out, ndocs


def key_hash(s: str) -> str:
    """Text-free id of a sentence, as listed in dataset/exclude.tsv."""
    return hashlib.sha256(key(s).encode()).hexdigest()[:16]


def read_exclude(path: Path) -> set[str]:
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines()
    return {ln.split("\t", 1)[0] for ln in lines if ln and not ln.startswith("#")}


def contaminated(train_files: list[Path], keys: set[str]) -> set[str]:
    """Keys that occur as a sentence anywhere in the train text."""
    found: set[str] = set()
    for path in train_files:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for n, line in enumerate(fh):
                for s in sentences(line):
                    k = key(s)
                    if k in keys:
                        found.add(k)
                if n % 10_000_000 == 0:
                    print(f"  scan {path.name}: {n:,} lines", file=sys.stderr, flush=True)
    return found


def _candidates(split_dir: Path, sources: list[str], args) -> tuple[dict, dict]:
    """Per (source, split): hash-ordered candidates after the template filter."""
    seen_skel: set[str] = set()
    cands, stats = {}, {}
    for src in sources:
        for split in ("test", "dev"):
            sents, ndocs = pool(split_dir / f"{src}.{split}.txt", args.per_doc)
            uniq = []
            for s in sorted(sents, key=_h):
                sk = skeleton(s)
                if sk not in seen_skel:
                    seen_skel.add(sk)
                    uniq.append(s)
            cands[src, split] = uniq[: 3 * args.per_register]
            stats[f"{src}.{split}"] = {
                "docs": ndocs,
                "eligible": len(sents),
                "after_template_filter": len(uniq),
            }
    return cands, stats


def _write(path: Path, split: str, chosen: dict, sources: list[str]) -> str:
    lines = [
        f"# vndiacritics held-out {split} set, built by scripts/make_eval.py.",
        "# Sentences from documents that scripts/split_docs.py held out of the tables.",
        "# Never commit: Wikipedia CC BY-SA 3.0, legal CC BY 4.0, OpenSubtitles ODC-BY.",
    ]
    for src in sources:
        lines += ["", f"# === register: {REGISTERS.get(src, src)} ===", *chosen[src, split]]
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--sources", nargs="+", default=list(REGISTERS))
    ap.add_argument("--per-register", type=int, default=1000)
    ap.add_argument("--per-doc", type=int, default=2)
    ap.add_argument(
        "--exclude", type=Path, default=Path(__file__).resolve().parents[1] / "dataset/exclude.tsv"
    )
    args = ap.parse_args(argv)
    excluded = read_exclude(args.exclude)

    cands, stats = _candidates(args.split_dir, args.sources, args)
    keys = {key(s) for c in cands.values() for s in c}
    train = [args.split_dir / f"{src}.train.txt" for src in args.sources]
    bad = contaminated(train, keys)
    chosen, used = {}, set()
    for (src, split), c in cands.items():
        keep = []
        for s in c:
            k = key(s)
            if k in bad or k in used or key_hash(s) in excluded:
                continue
            if len(keep) < args.per_register:
                used.add(k)
                keep.append(s)
        chosen[src, split] = keep
        st = stats[f"{src}.{split}"]
        st["candidates"] = len(c)
        st["dropped_in_train"] = sum(key(s) in bad for s in c)
        st["excluded"] = sum(key_hash(s) in excluded for s in c)
        st["written"] = len(keep)
    manifest = {
        "params": vars(args)
        | {
            "split_dir": str(args.split_dir),
            "outdir": str(args.outdir),
            "exclude": str(args.exclude),
        }
    }
    for split in ("dev", "test"):
        manifest[f"eval_{split}.txt"] = _write(
            args.outdir / f"eval_{split}.txt", split, chosen, args.sources
        )
    manifest["stats"] = stats
    (args.outdir / "eval_manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
