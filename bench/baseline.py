"""Precise throughput + accuracy baseline for optimization work.

Times the whole held-out dev gold in one span (no per-sentence clock calls in the
loop) and reports its strict and normalized accuracy. Run before and after any
change; tune on dev only (bench/holdout_eval.py --split test is for releases).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vndiacritics.eval import read_gold, score
from vndiacritics.model import Model
from vndiacritics.normalize import strip_accent_keep_case


def timed(model, sents, reps=5):
    rates = []
    for _ in range(reps):
        t = time.perf_counter()
        for s in sents:
            model.restore(s)
        rates.append(len(sents) / (time.perf_counter() - t))
    return statistics.median(rates), rates


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "vndiacritics/data")
    ap.add_argument("--gold", type=Path, default=None, help="default: <data>/eval_dev.txt")
    ap.add_argument("--tag", default="", help="suffix for the results file")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    gold_path = args.gold or args.data / "eval_dev.txt"

    model = Model.load(args.data)
    gold = read_gold(gold_path.read_text(encoding="utf-8"))
    bare = [strip_accent_keep_case(s) for s in gold]
    rate, runs = timed(model, bare, args.reps)
    pred = [model.restore(s) for s in bare]
    strict = score(gold, pred).accuracy
    normalized = score(gold, pred, normalize=True).accuracy

    out = {
        "data": str(args.data),
        "gold": str(gold_path),
        "sentences": len(gold),
        "accuracy": round(strict, 4),
        "normalized": round(normalized, 4),
        "sent_per_s": round(rate),
        "runs": [round(r) for r in runs],
    }
    suffix = f"_{args.tag}" if args.tag else ""
    (ROOT / f"bench/baseline_results{suffix}.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    label = args.tag or "default"
    print(
        f"[{label}] {gold_path.name}: {strict:.2%} (normalized {normalized:.2%})  "
        f"{rate:.0f} sent/s (range {min(runs):.0f}-{max(runs):.0f})"
    )
    print(f"GATE dev >= 97.38%: {'PASS' if strict >= 0.9738 else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
