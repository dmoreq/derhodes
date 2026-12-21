"""Real local Apple M3 benchmark for Option 6 (TaggerV2 + v4 Viterbi, no LM)."""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("VN_ROOT", Path(__file__).resolve().parents[2]))
os.environ["VN_ROOT"] = str(ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neural"))
sys.path.insert(0, str(ROOT))

from bench_opt8_lite import beam_hypotheses_gated, compute_emissions_fast, load_tagger_v2_dtype
from eval_v2 import load_eval_sets

from vndiacritics.eval import score
from vndiacritics.model import Model
from vndiacritics.normalize import strip_accent_keep_case

TV2 = str(ROOT / ".tmp/neural/lm/tagger_v2_best.pt")
VOCAB = str(ROOT / ".tmp/neural/lm/lm_vocab.json")
VD_DATA = ROOT / ".tmp/corpus_v4/data"
# Locked Option 6 weights: [tv2, ng]
W_OPT6 = (2.94, 0.91)


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**2)


def sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()


def stratified_sample(regs: dict[str, list[str]], n: int = 150) -> tuple[list[str], list[str]]:
    keys = list(regs.keys())
    per = max(1, n // len(keys))
    G: list[str] = []
    for k in keys:
        G.extend(regs[k][:per])
    for k in keys:
        if len(G) >= n:
            break
        G.extend(regs[k][per : per + (n - len(G))])
    G = G[:n]
    return G, [strip_accent_keep_case(g) for g in G]


def pick_best(hyps):
    return max(hyps, key=lambda h: W_OPT6[0] * h[1][0] + W_OPT6[1] * h[2])[0]


def bench_opt6(
    label: str,
    dev: torch.device,
    dtype: torch.dtype,
    r,
    G,
    S,
    b1_n: int,
    beam: int,
    tau: float | None,
):
    t0 = time.perf_counter()
    n_tv2, tbl_tv2, tok_tv2 = load_tagger_v2_dtype(TV2, VOCAB, dev, dtype)
    load_s = time.perf_counter() - t0
    _ = compute_emissions_fast(
        n_tv2, tbl_tv2, tok_tv2, S[:4], dev, batch_size=4, use_native_dtype=True
    )
    sync(dev)

    # b=1 real-time
    lat_tot, lat_em, lat_bm = [], [], []
    fast_cnt = 0
    for s in S[:b1_n]:
        sync(dev)
        t_s = time.perf_counter()
        em = compute_emissions_fast(
            n_tv2, tbl_tv2, tok_tv2, [s], dev, batch_size=1, use_native_dtype=True
        )
        sync(dev)
        t_e = time.perf_counter()
        hyps, is_f = beam_hypotheses_gated(
            r, s, em[0], beam_size=beam, margin_tau=tau, use_tri=True, use_case=True
        )
        _ = pick_best(hyps)
        t_b = time.perf_counter()
        if is_f:
            fast_cnt += 1
        lat_em.append((t_e - t_s) * 1000.0)
        lat_bm.append((t_b - t_e) * 1000.0)
        lat_tot.append((t_b - t_s) * 1000.0)

    # b=64 batched + accuracy
    sync(dev)
    t0 = time.perf_counter()
    em_all = compute_emissions_fast(
        n_tv2, tbl_tv2, tok_tv2, S, dev, batch_size=64, use_native_dtype=True
    )
    sync(dev)
    t_em_b = (time.perf_counter() - t0) * 1000.0 / len(S)
    t0 = time.perf_counter()
    preds = []
    f_b = 0
    for s, e in zip(S, em_all):
        h, is_f = beam_hypotheses_gated(
            r, s, e, beam_size=beam, margin_tau=tau, use_tri=True, use_case=True
        )
        preds.append(pick_best(h))
        if is_f:
            f_b += 1
    t_bm_b = (time.perf_counter() - t0) * 1000.0 / len(S)
    sc = score(G, preds)

    arr = np.array(lat_tot)
    res = {
        "device": str(dev),
        "dtype": str(dtype).replace("torch.", ""),
        "beam": beam,
        "tau": tau,
        "load_s": round(load_s, 2),
        "max_rss_mb": round(rss_mb(), 1),
        "b1": {
            "n": b1_n,
            "fast_pct": round(100.0 * fast_cnt / b1_n, 1),
            "mean_ms": round(float(arr.mean()), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "em_ms": round(float(np.mean(lat_em)), 2),
            "bm_ms": round(float(np.mean(lat_bm)), 2),
        },
        "b64": {
            "n": len(S),
            "acc": round(sc.accuracy * 100.0, 2),
            "skipped": sc.skipped,
            "fast_pct": round(100.0 * f_b / len(S), 1),
            "total_ms": round(t_em_b + t_bm_b, 2),
            "em_ms": round(t_em_b, 2),
            "bm_ms": round(t_bm_b, 2),
        },
    }
    del n_tv2
    if dev.type == "mps":
        torch.mps.empty_cache()
    print(f"[{label}] {json.dumps(res)}", flush=True)
    return res


def main() -> int:
    t0 = time.perf_counter()
    m = Model.load(VD_DATA)
    r = m._restorer
    t_v4 = time.perf_counter() - t0
    rss_v4 = rss_mb()
    print(f"v4_full loaded in {t_v4:.2f}s | max_rss={rss_v4:.1f} MB", flush=True)

    sets_all = load_eval_sets()
    G, S = stratified_sample(sets_all["ext-tune"], n=150)

    out = {
        "hardware": "Apple M3 (16 GB)",
        "v4_full_load_s": round(t_v4, 2),
        "v4_full_max_rss_mb": round(rss_v4, 1),
        "results": {},
    }

    mps = torch.device("mps")
    out["results"]["opt6_orig_B32_mps"] = bench_opt6(
        "opt6_orig_B32_mps", mps, torch.float16, r, G, S, 100, 32, None
    )
    out["results"]["opt6_tau5_B16_mps"] = bench_opt6(
        "opt6_tau5_B16_mps", mps, torch.float16, r, G, S, 100, 16, 5.0
    )
    out["results"]["opt6_tau5_B8_mps"] = bench_opt6(
        "opt6_tau5_B8_mps", mps, torch.float16, r, G, S, 100, 8, 5.0
    )

    cpu = torch.device("cpu")
    out["results"]["opt6_tau5_B8_cpu"] = bench_opt6(
        "opt6_tau5_B8_cpu", cpu, torch.float32, r, G, S, 50, 8, 5.0
    )

    out_path = ROOT / "results/2026-12-21_opt6_opt8/local_m3_opt6.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
