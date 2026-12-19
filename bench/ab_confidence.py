"""A/B the bigram_conf_k Jelinek-Mercer blend against both gold corpora.

Grades the reference pipelines for several K values plus the canonical
number-context bug sentence, so the chosen default comes from measurement.
Output feeds docs/reports/2026-10-25-number-context-fix.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vndiacritics.data import load_unigram
from vndiacritics.eval import read_gold, score
from vndiacritics.index import CandidateIndex
from vndiacritics.model import Model
from vndiacritics.normalize import strip_accent_keep_case
from vndiacritics.restore import Restorer
from vndiacritics.store import BigramStore

IN_DOMAIN = ROOT / "vndiacritics/data/in_domain.txt"
OUT_DOMAIN = ROOT / "bench/data/diacritic_eval_v0.txt"
BUG = "tang 12.5% trong nam 2025"
KS = [0, 10, 100, 1000, 10000]


def gold(path: Path) -> list[str]:
    return read_gold(path.read_text(encoding="utf-8"))


def grade(restorer: Restorer, golds: list[str]) -> float:
    preds = [restorer.restore(strip_accent_keep_case(g)) for g in golds]
    return score(golds, preds).accuracy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data", type=Path, default=ROOT / "vndiacritics/data", help="corpus directory"
    )
    ap.add_argument(
        "--gold",
        type=Path,
        nargs="+",
        default=[IN_DOMAIN, OUT_DOMAIN],
        help="gold files to grade; tune on <data>/eval_dev.txt, never on eval_test.txt",
    )
    ap.add_argument("--ks", type=int, nargs="+", default=KS, help="bigram_conf_k values")
    args = ap.parse_args()
    uni = load_unigram(args.data / "uni.tsv")
    index = CandidateIndex(uni)
    Model.load(args.data)  # builds bi.trie if the directory has only the TSV
    store = BigramStore.load(args.data / "bi.trie")
    golds = [gold(g) for g in args.gold]
    bare = strip_accent_keep_case(BUG)

    print(f"{'K':>6} | " + " | ".join(f"{g.name[:14]:>14}" for g in args.gold) + " | bug sentence")
    print("-" * 80)
    for k in args.ks:
        r = Restorer(uni, index, store, bigram_conf_k=k)
        accs = " | ".join(f"{grade(r, g) * 100:>13.4f}%" for g in golds)
        print(f"{k:>6} | {accs} | {r.restore(bare)}")


if __name__ == "__main__":
    main()
