"""Load time, memory, latency and throughput of the shipped configuration on dev.

Run alone, from the repository root:
    PYTHONPATH=. python results/2026-12-22_docs/runtime.py
"""

import json
import resource
import statistics
import sys
import time

from derhodes.data import DATA_DIR
from derhodes.eval import read_registers
from derhodes.model import Model
from derhodes.normalize import strip_accent_keep_case

RUNS = 3
WARM_UP = 200


def peak_rss_mb() -> int:
    """Peak resident memory. ru_maxrss is in bytes on macOS, in KiB on Linux."""
    unit = 1 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e6)


def main() -> None:
    start = time.perf_counter()
    model = Model.load()
    load_s = time.perf_counter() - start
    rss_load = peak_rss_mb()

    registers = read_registers((DATA_DIR / "eval_dev.txt").read_text(encoding="utf-8"))
    inputs = [strip_accent_keep_case(s) for lines in registers.values() for s in lines]
    for s in inputs[:WARM_UP]:
        model.restore(s)

    latency: list[float] = []
    rates: list[float] = []
    for _ in range(RUNS):
        run_start = time.perf_counter()
        for s in inputs:
            t = time.perf_counter()
            model.restore(s)
            latency.append((time.perf_counter() - t) * 1e3)
        rates.append(len(inputs) / (time.perf_counter() - run_start))
    latency.sort()
    rss_eval = peak_rss_mb()

    start = time.perf_counter()
    model.restore("toi yeu viet nam", case="correct")
    case_s = time.perf_counter() - start

    out = {
        "python": sys.version.split()[0],
        "gold": "eval_dev.txt",
        "sentences": len(inputs),
        "tokens": sum(len(s.split()) for s in inputs),
        "load_s": round(load_s, 2),
        "peak_rss_mb_after_load": rss_load,
        "peak_rss_mb_after_eval": rss_eval,
        "sentences_per_s_median": round(statistics.median(rates)),
        "sentences_per_s_runs": [round(r) for r in rates],
        "latency_ms_p50": round(latency[len(latency) // 2], 2),
        "latency_ms_p95": round(latency[int(len(latency) * 0.95)], 2),
        "first_case_correct_call_s": round(case_s, 2),
        "peak_rss_mb_after_case_correct": peak_rss_mb(),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
