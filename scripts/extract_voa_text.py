"""Extract VOA Tiếng Việt news text from the Multilingual Open Text (MOT) release.

Input: the directory unpacked from MOT v1.11 `vie_voatiengviet.tgz`
(https://github.com/bltlab/mot, CC BY 4.0; VOA source text is public domain).
Each JSON file is one page with its own sentence segmentation. Article and audio
(radio script) pages are kept; video and photo pages are mostly captions.

Output: one sentence per line, each page opened by DOC_MARK + page id, the
format scripts/split_docs.py splits by document. Pages are read in sorted file
order, so the output is deterministic.

--exclude drops every sentence that also occurs in an eval gold, compared
without accents, case, spaces and punctuation, and every sentence that shares
an 8-word run with one (a quoted or lightly edited copy): the eval sets stay
fixed and the tables never see their sentences.

Usage:
  python scripts/extract_voa_text.py MOT_DIR OUT.txt --exclude vndiacritics/data/eval_*.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from split_docs import DOC_MARK

from vndiacritics.normalize import strip_accent

KINDS = ("article", "audio")
_URL = re.compile(r"https?://|www\.|\.com\b", re.IGNORECASE)
_NON_WORD = re.compile(r"[\W_]+")


def contamination_key(s: str) -> str:
    """Accent-, case-, space- and punctuation-free key: catches re-tokenised copies."""
    return _NON_WORD.sub("", strip_accent(unicodedata.normalize("NFC", s).lower()))


def keep(line: str) -> bool:
    if len(line) < 12 or _URL.search(line):
        return False
    if sum(ch.isalpha() for ch in line) < 0.5 * len(line):
        return False
    return any("\u00c0" <= ch <= "\u1ef9" or ch in "đĐ" for ch in line)


RUN = 8


def _words(s: str) -> list[str]:
    return _NON_WORD.sub(" ", strip_accent(unicodedata.normalize("NFC", s).lower())).split()


def _runs(s: str) -> set[str]:
    w = _words(s)
    return {" ".join(w[i : i + RUN]) for i in range(len(w) - RUN + 1)}


def read_exclude(paths: list[Path]) -> tuple[set[str], set[str]]:
    keys, runs = set(), set()
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                keys.add(contamination_key(line))
                runs |= _runs(line)
    return keys, runs


def sentences(page: dict) -> list[str]:
    out = []
    for para in page.get("sentences") or []:
        for s in para:
            s = " ".join(unicodedata.normalize("NFC", s).split())
            if keep(s):
                out.append(s)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mot_dir", type=Path, help="unpacked vie_voatiengviet/")
    ap.add_argument("out", type=Path)
    ap.add_argument("--exclude", type=Path, nargs="*", default=[])
    args = ap.parse_args()
    bad, bad_runs = read_exclude(args.exclude)
    pages = kept = dropped = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for kind in KINDS:
            for path in sorted((args.mot_dir / kind).glob("*.json")):
                page = json.loads(path.read_text(encoding="utf-8"))
                lines = []
                for s in sentences(page):
                    if contamination_key(s) in bad or not _runs(s).isdisjoint(bad_runs):
                        dropped += 1
                    else:
                        lines.append(s)
                if not lines:
                    continue
                pages += 1
                kept += len(lines)
                fh.write(f"{DOC_MARK}{kind}/{path.stem}\n")
                fh.write("\n".join(lines) + "\n")
    print(f"pages {pages}, sentences {kept}, dropped as eval copies {dropped} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
