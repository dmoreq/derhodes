"""Real local Apple M3 benchmark for 8a-Compact (W4A16_full + v4_bi_only + B=16 + tau=5.0)."""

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

from bench_opt8_lite import (
    beam_hypotheses_gated,
    compute_emissions_fast,
    load_lm_dtype,
    load_tagger_v2_dtype,
)
from eval_v2 import load_eval_sets
from quant_opt8 import module_bytes_mb, quantize_module_inplace, score_quant_lm_features
from rescore import build_feature_matrices, score_subset

from vndiacritics.data import load_unigram
from vndiacritics.index import CandidateIndex
from vndiacritics.normalize import strip_accent_keep_case
from vndiacritics.restore import Restorer
from vndiacritics.store import BigramStore

TV2 = str(ROOT / ".tmp/neural/lm/tagger_v2_best.pt")
L2R = str(ROOT / ".tmp/neural/lm/lm_l2r_best.pt")
R2L = str(ROOT / ".tmp/neural/lm/lm_r2l_best.pt")
VOCAB = str(ROOT / ".tmp/neural/lm/lm_vocab.json")
VD_DATA = ROOT / ".tmp/corpus_v4/data"
W_BI = np.array([1.651, 0.141, 1.547, 1.696, 1.212, 0.876], dtype=np.float64)


def rss_mb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**2)


def sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def load_v4_bi_only() -> Restorer:
    uni = load_unigram(VD_DATA / "uni.tsv")
    bi = BigramStore.load(VD_DATA / "bi.trie")
    settings = json.loads((VD_DATA / "model.json").read_text(encoding="utf-8"))
    return Restorer(
        uni,
        CandidateIndex(uni),
        bi,
        bigram_conf_k=int(settings["bigram_conf_k"]),
        truecaser_factory=None,
        trigram=None,
        case_evidence=None,
    )


def stratified_sample(regs: dict[str, list[str]], n: int = 150) -> tuple[list[str], list[str]]:
    """Sample evenly across registers (news + conversational) for representative latency."""
    keys = list(regs.keys())
    per = max(1, n // len(keys))
    G: list[str] = []
    for k in keys:
        G.extend(regs[k][:per])
    # Top up if needed
    for k in keys:
        if len(G) >= n:
            break
        extra = regs[k][per : per + (n - len(G))]
        G.extend(extra)
    G = G[:n]
    return G, [strip_accent_keep_case(g) for g in G]


def bench_device(
    label: str,
    dev: torch.device,
    quant_bits: tuple[int, int] | None,
    r: Restorer,
    G: list[str],
    S: list[str],
    b1_n: int,
    run_batched: bool = True,
) -> dict:
    dtype = torch.float16 if dev.type == "mps" else torch.float32
    t0 = time.perf_counter()
    n_tv2, tbl_tv2, tok_tv2 = load_tagger_v2_dtype(TV2, VOCAB, dev, dtype)
    n_l2r, tok_l2r, rev_l2r, _, _ = load_lm_dtype(L2R, VOCAB, dev, dtype)
    n_r2l, tok_r2l, rev_r2l, _, _ = load_lm_dtype(R2L, VOCAB, dev, dtype)
    if quant_bits is not None:
        lb, eb = quant_bits
        quantize_module_inplace(n_tv2, lb, eb)
        quantize_module_inplace(n_l2r, lb, eb)
        quantize_module_inplace(n_r2l, lb, eb)
        n_tv2.to(dev)
        n_l2r.to(dev)
        n_r2l.to(dev)
    load_s = time.perf_counter() - t0
    sz_mb = module_bytes_mb(n_tv2) + module_bytes_mb(n_l2r) + module_bytes_mb(n_r2l)

    # Warmup
    w_s = S[:4]
    em_w = compute_emissions_fast(
        n_tv2, tbl_tv2, tok_tv2, w_s, dev, batch_size=4, use_native_dtype=True
    )
    h_w = [
        beam_hypotheses_gated(r, s, e, beam_size=16, margin_tau=5.0, use_tri=False, use_case=False)[
            0
        ]
        for s, e in zip(w_s, em_w)
    ]
    if quant_bits is not None:
        _ = score_quant_lm_features(n_l2r, tok_l2r, rev_l2r, h_w, dev, batch_size=8)
    else:
        from bench_opt8_lite import score_lm_features_fast

        _ = score_lm_features_fast(
            n_l2r, tok_l2r, rev_l2r, h_w, dev, batch_size=8, chunked_ce=True, use_native_dtype=True
        )
    sync(dev)

    # 1. Single-sentence (batch=1) real-time latency
    lat_tot, lat_em, lat_bm, lat_lm = [], [], [], []
    fast_cnt = 0
    avg_b = []
    for s in S[:b1_n]:
        sync(dev)
        t_start = time.perf_counter()
        em2 = compute_emissions_fast(
            n_tv2, tbl_tv2, tok_tv2, [s], dev, batch_size=1, use_native_dtype=True
        )
        sync(dev)
        t_e = time.perf_counter()
        hyps, is_f = beam_hypotheses_gated(
            r, s, em2[0], beam_size=16, margin_tau=5.0, use_tri=False, use_case=False
        )
        t_b = time.perf_counter()
        avg_b.append(len(hyps))
        if is_f:
            fast_cnt += 1
            t_l = t_b
        else:
            if quant_bits is not None:
                lf1 = score_quant_lm_features(
                    n_l2r, tok_l2r, rev_l2r, [hyps], dev, batch_size=max(len(hyps), 1)
                )
                lf2 = score_quant_lm_features(
                    n_r2l, tok_r2l, rev_r2l, [hyps], dev, batch_size=max(len(hyps), 1)
                )
            else:
                from bench_opt8_lite import score_lm_features_fast

                lf1, _, _ = score_lm_features_fast(
                    n_l2r,
                    tok_l2r,
                    rev_l2r,
                    [hyps],
                    dev,
                    batch_size=max(len(hyps), 1),
                    chunked_ce=True,
                    use_native_dtype=True,
                )
                lf2, _, _ = score_lm_features_fast(
                    n_r2l,
                    tok_r2l,
                    rev_r2l,
                    [hyps],
                    dev,
                    batch_size=max(len(hyps), 1),
                    chunked_ce=True,
                    use_native_dtype=True,
                )
            mats, _ = build_feature_matrices([hyps], ["tv2"], [lf1, lf2], ["l2r", "r2l"])
            _ = int(np.argmax(mats[0] @ W_BI))
            sync(dev)
            t_l = time.perf_counter()
        lat_em.append((t_e - t_start) * 1000.0)
        lat_bm.append((t_b - t_e) * 1000.0)
        lat_lm.append((t_l - t_b) * 1000.0)
        lat_tot.append((t_l - t_start) * 1000.0)

    arr = np.array(lat_tot)
    res: dict = {
        "device": str(dev),
        "neural_mb": round(sz_mb, 1),
        "load_s": round(load_s, 2),
        "max_rss_mb": round(rss_mb(), 1),
        "b1": {
            "n": b1_n,
            "fast_pct": round(100.0 * fast_cnt / b1_n, 1),
            "avg_beam": round(float(np.mean(avg_b)), 2),
            "mean_ms": round(float(arr.mean()), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "em_mean_ms": round(float(np.mean(lat_em)), 2),
            "bm_mean_ms": round(float(np.mean(lat_bm)), 2),
            "lm_mean_ms": round(float(np.mean(lat_lm)), 2),
        },
    }

    # 2. Batched (batch=64) throughput + accuracy check
    if run_batched:
        sync(dev)
        t0 = time.perf_counter()
        em2 = compute_emissions_fast(
            n_tv2, tbl_tv2, tok_tv2, S, dev, batch_size=64, use_native_dtype=True
        )
        sync(dev)
        t_em = (time.perf_counter() - t0) * 1000.0 / len(S)
        t0 = time.perf_counter()
        hyps_all, f_cnt = [], 0
        for s, e in zip(S, em2):
            h, is_f = beam_hypotheses_gated(
                r, s, e, beam_size=16, margin_tau=5.0, use_tri=False, use_case=False
            )
            hyps_all.append(h)
            if is_f:
                f_cnt += 1
        t_bm = (time.perf_counter() - t0) * 1000.0 / len(S)
        sync(dev)
        t0 = time.perf_counter()
        if quant_bits is not None:
            lf1 = score_quant_lm_features(n_l2r, tok_l2r, rev_l2r, hyps_all, dev, batch_size=64)
            lf2 = score_quant_lm_features(n_r2l, tok_r2l, rev_r2l, hyps_all, dev, batch_size=64)
        else:
            from bench_opt8_lite import score_lm_features_fast

            lf1, _, _ = score_lm_features_fast(
                n_l2r,
                tok_l2r,
                rev_l2r,
                hyps_all,
                dev,
                batch_size=64,
                chunked_ce=True,
                use_native_dtype=True,
            )
            lf2, _, _ = score_lm_features_fast(
                n_r2l,
                tok_r2l,
                rev_r2l,
                hyps_all,
                dev,
                batch_size=64,
                chunked_ce=True,
                use_native_dtype=True,
            )
        sync(dev)
        t_lm = (time.perf_counter() - t0) * 1000.0 / len(S)
        mats, _ = build_feature_matrices(hyps_all, ["tv2"], [lf1, lf2], ["l2r", "r2l"])
        sc, _ = score_subset(G, hyps_all, mats, W_BI, list(range(len(S))))
        res["b64"] = {
            "n": len(S),
            "acc": round(sc.accuracy * 100.0, 2),
            "skipped": sc.skipped,
            "fast_pct": round(100.0 * f_cnt / len(S), 1),
            "avg_beam": round(float(np.mean([len(h) for h in hyps_all])), 2),
            "total_ms": round(t_em + t_bm + t_lm, 2),
            "em_ms": round(t_em, 2),
            "bm_ms": round(t_bm, 2),
            "lm_ms": round(t_lm, 2),
        }

    del n_tv2, n_l2r, n_r2l
    if dev.type == "mps":
        torch.mps.empty_cache()
    print(f"[{label}] {json.dumps(res)}", flush=True)
    return res


def main() -> int:
    print("Loading v4_bi_only...", flush=True)
    t0 = time.perf_counter()
    r = load_v4_bi_only()
    t_v4 = time.perf_counter() - t0
    rss_v4 = rss_mb()
    print(f"v4_bi_only loaded in {t_v4:.2f}s | max_rss={rss_v4:.1f} MB", flush=True)

    sets_all = load_eval_sets()
    G, S = stratified_sample(sets_all["ext-tune"], n=150)

    out: dict = {
        "hardware": "Apple M3 (16 GB)",
        "torch": torch.__version__,
        "v4_bi_only_load_s": round(t_v4, 2),
        "v4_bi_only_max_rss_mb": round(rss_v4, 1),
        "sample_n": len(S),
        "results": {},
    }

    mps = torch.device("mps")
    out["results"]["8a_compact_w4_mps"] = bench_device(
        "8a_compact_w4_mps", mps, (4, 4), r, G, S, b1_n=100, run_batched=True
    )
    out["results"]["8a_bionly_fp16_mps"] = bench_device(
        "8a_bionly_fp16_mps", mps, None, r, G, S, b1_n=100, run_batched=True
    )

    # Also measure Option 5 (TaggerV2 greedy fp16 on MPS) & small CPU check for 8a-Compact
    n_tv2, tbl_tv2, tok_tv2 = load_tagger_v2_dtype(TV2, VOCAB, mps, torch.float16)
    _ = compute_emissions_fast(
        n_tv2, tbl_tv2, tok_tv2, S[:4], mps, batch_size=4, use_native_dtype=True
    )
    sync(mps)
    l_tv2 = []
    for s in S[:100]:
        sync(mps)
        t0 = time.perf_counter()
        _ = compute_emissions_fast(
            n_tv2, tbl_tv2, tok_tv2, [s], mps, batch_size=1, use_native_dtype=True
        )
        sync(mps)
        l_tv2.append((time.perf_counter() - t0) * 1000.0)
    arr_t = np.array(l_tv2)
    out["results"]["opt5_tv2_fp16_mps"] = {
        "mean_ms": round(float(arr_t.mean()), 2),
        "p50_ms": round(float(np.percentile(arr_t, 50)), 2),
        "p95_ms": round(float(np.percentile(arr_t, 95)), 2),
        "p99_ms": round(float(np.percentile(arr_t, 99)), 2),
    }
    print(f"[opt5_tv2_fp16_mps] {json.dumps(out['results']['opt5_tv2_fp16_mps'])}", flush=True)
    del n_tv2
    torch.mps.empty_cache()

    # CPU check (n=25 to stay fast & clean)
    cpu = torch.device("cpu")
    out["results"]["8a_compact_w4_cpu"] = bench_device(
        "8a_compact_w4_cpu", cpu, (4, 4), r, G[:25], S[:25], b1_n=25, run_batched=False
    )

    out_path = ROOT / "results/2026-12-21_opt6_opt8/local_m3_8a_compact.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
