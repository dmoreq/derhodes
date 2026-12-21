"""Accuracy on the held-out golds (scripts/make_eval.py), with 95% intervals.

Tune on --split dev; report --split test once per release. --split external
grades scripts/make_external_eval.py's gold (sources the tables never used),
which is never used for tuning either; --split nrl grades nrl-ai/vn-diacritic-eval
as published (eval_nrl.txt, same script), to compare with nom-vn's numbers. --baseline identity|unigram grades a
reference system instead of the model (the accent-free input itself, or the
most frequent form of each syllable in uni.tsv). Per register:
strict and normalized token accuracy, a sentence-level bootstrap interval,
and sentence accuracy (every token right). Writes bench/holdout_<split>.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vndiacritics.data import load_unigram
from vndiacritics.eval import bootstrap_ci, read_registers, score
from vndiacritics.model import Model
from vndiacritics.normalize import strip_accent, strip_accent_keep_case

_WORD = re.compile(r"\w+")


def unigram_baseline(data: Path):
    """Each syllable -> its most frequent accented form; case copied from the input."""
    best: dict[str, tuple[int, str]] = {}
    for form, count in load_unigram(data / "uni.tsv").items():
        k = strip_accent(form)
        if count > best.get(k, (0, ""))[0]:
            best[k] = (count, form)

    def word(m: re.Match) -> str:
        w = m.group()
        form = best.get(w.lower(), (0, w.lower()))[1]
        if w.isupper() and len(w) > 1:
            return form.upper()
        return form[0].upper() + form[1:] if w[0].isupper() else form

    return lambda text: _WORD.sub(word, text)


def grade(gold: list[str], pred: list[str]) -> dict:
    rows = [
        (r.correct, r.total) for r in (score([g], [p]) for g, p in zip(gold, pred, strict=True))
    ]
    lo, hi = bootstrap_ci(rows)
    s, n = score(gold, pred), score(gold, pred, normalize=True)
    return {
        "sentences": len(gold),
        "tokens": s.total,
        "errors": s.total - s.correct,
        "accuracy": round(s.accuracy, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "normalized": round(n.accuracy, 4),
        "sentence_accuracy": round(sum(c == t for c, t in rows) / len(rows), 4),
        "skipped": s.skipped,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["dev", "test", "external", "nrl"], default="dev")
    ap.add_argument(
        "--data", type=Path, default=ROOT / "vndiacritics/data", help="corpus directory"
    )
    ap.add_argument("--gold", type=Path, default=None, help="default: <data>/eval_<split>.txt")
    ap.add_argument("--baseline", choices=["identity", "unigram"], default=None)
    args = ap.parse_args()
    gold_path = args.gold or args.data / f"eval_{args.split}.txt"
    if args.baseline == "identity":
        restore = str
    elif args.baseline == "unigram":
        restore = unigram_baseline(args.data)
    else:
        restore = Model.load(args.data).restore

    out: dict[str, dict] = {}
    everything: tuple[list[str], list[str]] = ([], [])
    for reg, gold in read_registers(gold_path.read_text(encoding="utf-8")).items():
        pred = [restore(strip_accent_keep_case(g)) for g in gold]
        out[reg] = grade(gold, pred)
        everything[0].extend(gold)
        everything[1].extend(pred)
    out["_overall"] = grade(*everything)

    suffix = f"_{args.baseline}" if args.baseline else ""
    dest = ROOT / f"bench/holdout_{args.split}{suffix}.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for reg, r in out.items():
        lo, hi = r["ci95"]
        print(
            f"{reg:22s} {r['accuracy']:.2%} [{lo:.2%}, {hi:.2%}]  norm {r['normalized']:.2%}  "
            f"sent {r['sentence_accuracy']:.1%}  ({r['errors']} err / {r['tokens']} tok)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
