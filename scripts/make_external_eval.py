"""Build the external gold: pinned public sentences from sources the tables never used.

The held-out golds (scripts/make_eval.py) come from the same three sources as
the tables, so they measure unseen documents, not unseen sources. This gold
measures source shift:

- Tatoeba (OPUS v2023-04-12 monolingual, CC BY 2.0 FR): short everyday
  sentences written by volunteers.
- UD_Vietnamese-VTB (tag r2.19, CC BY-SA 4.0): VLSP treebank news and
  narrative prose; the `# text` lines, detokenised (" ," -> ",").

Steps: fetch each pinned file (SHA-256 checked), keep the `eligible`
sentences of scripts/make_eval.py, drop duplicates, drop every sentence that
also occurs in SOURCE.train.txt (same contamination key as make_eval), order
by hash and keep the first --per-register.

It also writes eval_nrl.txt: `nrl-ai/vn-diacritic-eval` (pinned commit,
CC BY-SA 4.0) exactly as published, all 1,227 sentences of its four splits,
so results compare with the numbers nom-vn reports. Nothing is filtered or
dropped there; the manifest counts the sentences that also occur in train.

Outputs (into --outdir; gitignored, never committed): eval_external.txt,
eval_nrl.txt (the `# === register: X ===` format) and
eval_external_manifest.json.

Usage:
  python scripts/make_external_eval.py --split-dir .tmp/corpus_v2/split \
      --fetch-dir .tmp/external --outdir vndiacritics/data
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import unicodedata
import urllib.request
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_eval import REGISTERS, _h, contaminated, eligible, key

_NRL = "https://huggingface.co/datasets/nrl-ai/vn-diacritic-eval/resolve/dded1e09859c319f6b8d8eb09cc1e25b4a495e3d"
_UD = "https://raw.githubusercontent.com/UniversalDependencies/UD_Vietnamese-VTB/4216d3aed0fa8a11d61284df0776a8a17d7fe6aa"
# name -> (url, sha256)
FILES = {
    "tatoeba-vi-v2023-04-12.txt.gz": (
        "https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/mono/vi.txt.gz",
        "3c4188d7d83870d9b684ed7d67c2c4381a2332e52021b05f3c11915f58e1f590",
    ),
    "vi_vtb-ud-train.conllu": (
        f"{_UD}/vi_vtb-ud-train.conllu",
        "1df180722db99b724f7368aca50597133bee28606de3394cd8d12a57da89978d",
    ),
    "vi_vtb-ud-dev.conllu": (
        f"{_UD}/vi_vtb-ud-dev.conllu",
        "0b779257b9225575b3b30e15d64cc4ef9945a77f8cceb9f92d794b483a2752dd",
    ),
    "vi_vtb-ud-test.conllu": (
        f"{_UD}/vi_vtb-ud-test.conllu",
        "abc1b0ea98661bbb494a8c0da123ba2fe1a3ef71322c380fe66468884d9b4285",
    ),
    "nrl-business_55.jsonl": (
        f"{_NRL}/business_55.jsonl",
        "40d9d667f0343f90055aa6c35680a7261994c4bc7b6d1f7d3377841fbeb3cfd9",
    ),
    "nrl-formal_72.jsonl": (
        f"{_NRL}/formal_72.jsonl",
        "73296ee1b6d2ad65c9b92fbaf44a71d7c0ea1a2014df5d1c1801e0540057481c",
    ),
    "nrl-conversational_300.jsonl": (
        f"{_NRL}/conversational_300.jsonl",
        "486cb50e3b0d92e937616727cd10ad7190ffab84f545da97c9f5a2c5eb848b36",
    ),
    "nrl-literary_800.jsonl": (
        f"{_NRL}/literary_800.jsonl",
        "70f58744c1ae0225b02c79b92136140eaa79cb1ad484752baed4146672e34fdf",
    ),
}
SOURCES = {
    "tatoeba": ("conversational (Tatoeba)", ["tatoeba-vi-v2023-04-12.txt.gz"]),
    "ud-vtb": (
        "news (UD-VTB)",
        ["vi_vtb-ud-train.conllu", "vi_vtb-ud-dev.conllu", "vi_vtb-ud-test.conllu"],
    ),
}
# nrl-ai split file -> register; literary_800 is the UD-VTB test split, tokenised.
NRL = {
    "nrl-business_55.jsonl": "business (nrl-ai)",
    "nrl-formal_72.jsonl": "formal (nrl-ai, UDHR)",
    "nrl-conversational_300.jsonl": "conversational (nrl-ai, Tatoeba)",
    "nrl-literary_800.jsonl": "literary (nrl-ai, UD-VTB test)",
}
_SPACE_BEFORE = re.compile(r"\s+([,.!?;:…%])")


def fetch(name: str, fetch_dir: Path) -> Path:
    """The pinned file, downloaded once; refuses a file whose SHA-256 differs."""
    url, sha = FILES[name]
    dest = fetch_dir / name
    if not dest.exists():
        print(f"fetching {name}", file=sys.stderr, flush=True)
        with urllib.request.urlopen(url, timeout=60) as resp:  # nosec B310: pinned https URL
            dest.write_bytes(resp.read())
    got = hashlib.sha256(dest.read_bytes()).hexdigest()
    if got != sha:
        raise SystemExit(f"{name}: sha256 {got} != pinned {sha}")
    return dest


def detok(s: str) -> str:
    """UD text keeps tokenizer spaces before punctuation: "Hà Nội , ..." -> "Hà Nội, ..."."""
    return _SPACE_BEFORE.sub(r"\1", s.strip())


def read_lines(path: Path) -> Iterator[str]:
    """Raw sentences of one pinned file: plain lines, or the `# text` lines of CoNLL-U."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            yield from (ln.strip() for ln in fh)
        return
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("# text"):
                yield detok(ln.split("=", 1)[1])


def candidates(paths: list[Path]) -> tuple[list[str], dict]:
    """Eligible, de-duplicated sentences of one source, in hash order."""
    raw = [unicodedata.normalize("NFC", s) for p in paths for s in read_lines(p) if s]
    ok = [s for s in raw if eligible(s)]
    uniq = list({key(s): s for s in ok}.values())
    return sorted(uniq, key=_h), {"raw": len(raw), "eligible": len(ok), "unique": len(uniq)}


def read_nrl(path: Path) -> list[str]:
    """Targets of one nrl-ai split, NFC, in published order."""
    with open(path, encoding="utf-8") as fh:
        return [unicodedata.normalize("NFC", json.loads(ln)["target"]) for ln in fh if ln.strip()]


def write_nrl(path: Path, nrl: dict[str, list[str]], bad: set[str]) -> tuple[str, dict]:
    lines = [
        "# nrl-ai/vn-diacritic-eval @ dded1e09, as published; built by scripts/make_external_eval.py.",
        "# Never commit: CC BY-SA 4.0 (sources CC0, UDHR, Tatoeba CC BY 2.0 FR, UD-VTB CC BY-SA 4.0).",
    ]
    stats = {}
    for name, register in NRL.items():
        lines += ["", f"# === register: {register} ===", *nrl[name]]
        stats[name] = {
            "sentences": len(nrl[name]),
            "in_train": sum(key(s) in bad for s in nrl[name]),
        }
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest(), stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", type=Path, required=True, help="SOURCE.train.txt files")
    ap.add_argument("--fetch-dir", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--per-register", type=int, default=1500)
    args = ap.parse_args(argv)
    args.fetch_dir.mkdir(parents=True, exist_ok=True)

    cands, stats = {}, {}
    for src, (_, names) in SOURCES.items():
        cands[src], stats[src] = candidates([fetch(n, args.fetch_dir) for n in names])
    nrl = {n: read_nrl(fetch(n, args.fetch_dir)) for n in NRL}
    keys = {key(s) for c in [*cands.values(), *nrl.values()] for s in c}
    bad = contaminated([args.split_dir / f"{s}.train.txt" for s in REGISTERS], keys)

    lines = [
        "# vndiacritics external gold, built by scripts/make_external_eval.py.",
        "# Sources the tables never used; sentences also found in the train text dropped.",
        "# Never commit: Tatoeba CC BY 2.0 FR, UD_Vietnamese-VTB CC BY-SA 4.0.",
    ]
    for src, (register, _) in SOURCES.items():
        clean = [s for s in cands[src] if key(s) not in bad]
        keep = clean[: args.per_register]
        stats[src] |= {"dropped_in_train": len(cands[src]) - len(clean), "written": len(keep)}
        lines += ["", f"# === register: {register} ===", *keep]
    text = "\n".join(lines) + "\n"
    (args.outdir / "eval_external.txt").write_text(text, encoding="utf-8")
    nrl_sha, stats["nrl"] = write_nrl(args.outdir / "eval_nrl.txt", nrl, bad)
    manifest = {
        "files": {n: sha for n, (_, sha) in FILES.items()},
        "per_register": args.per_register,
        "eval_external.txt": hashlib.sha256(text.encode()).hexdigest(),
        "eval_nrl.txt": nrl_sha,
        "stats": stats,
    }
    (args.outdir / "eval_external_manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
