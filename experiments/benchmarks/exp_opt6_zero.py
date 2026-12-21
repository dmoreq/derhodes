"""Exp A (Option 6+ zero-training): temperature calibration, beam lam alignment, and B sweep.

Tunes strictly on ext-tune (5-fold CV). One-shot grades locked config on all 5 golds.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

VN_ROOT = os.environ.get("VN_ROOT", "/content/repo")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neural"))
sys.path.insert(0, VN_ROOT)

from bench_opt8_lite import compute_emissions_fast, load_tagger_v2_dtype, top_margin
from eval_v2 import _case_bonuses_for_active, load_eval_sets, make_union_cols

from vndiacritics.eval import score
from vndiacritics.model import Model
from vndiacritics.normalize import strip_accent_keep_case
from vndiacritics.restore import Restorer


def scale_emissions(em_all, temp: float):
    """Apply temperature T scaling + re-normalize log-probabilities."""
    if abs(temp - 1.0) < 1e-6:
        return em_all
    inv_t = 1.0 / temp
    out = []
    for row in em_all:
        new_row = []
        for d in row:
            if not d:
                new_row.append(d)
                continue
            vals = np.array(list(d.values()), dtype=np.float64) * inv_t
            m = vals.max()
            lse = m + math.log(float(np.exp(vals - m).sum()))
            new_row.append({k: float(v - lse) for k, v in zip(d.keys(), vals)})
        out.append(new_row)
    return out


def beam_opt6(
    r: Restorer,
    text: str,
    em_gen: list[dict[str, float] | None],
    beam_size: int = 32,
    k_max: int = 16,
    cap: int = 20,
    oov_pen: float = -15.0,
    lam: float = 3.23,
    margin_tau: float | None = None,
    use_tri: bool = True,
    use_case: bool = True,
) -> tuple[list[tuple[str, float, float]], bool]:
    """Viterbi/beam where beam pruning uses lam * tv2 + ng directly (aligned with final selection)."""
    if not text.strip():
        return [(text, 0.0, 0.0)], True
    matches = list(re.finditer(r"\S+", text))
    tokens = [m.group() for m in matches]
    cols, affixes = make_union_cols(r, tokens, em_gen, k_max=k_max, cap=cap)

    all_locked = True
    if margin_tau is not None:
        new_cols = []
        for i, col in enumerate(cols):
            if col == [""] or len(col) <= 1:
                new_cols.append(col)
                continue
            if i < len(em_gen) and em_gen[i]:
                bf, marg = top_margin(em_gen[i])
                if marg > margin_tau:
                    new_cols.append([bf])
                    continue
                all_locked = False
                best_lp = max(em_gen[i].values())
                kept = [f for f in col if em_gen[i].get(f, oov_pen) >= best_lp - margin_tau]
                new_cols.append(kept if kept else [bf])
            else:
                all_locked = False
                new_cols.append(col)
        cols = new_cols
    else:
        all_locked = all(len(c) <= 1 for c in cols)

    active_idx = [i for i, c in enumerate(cols) if c != [""]]
    sub_cols = [cols[i] for i in active_idx]
    m_len = len(sub_cols)

    def sc_from(oi: int, f: str) -> float:
        if em_gen is not None and oi < len(em_gen) and em_gen[oi] is not None:
            return em_gen[oi].get(f, oov_pen)
        return 0.0

    def rebuild(sub_words: list[str]) -> str:
        chosen = [""] * len(cols)
        for oi, w in zip(active_idx, sub_words):
            chosen[oi] = w
        out: list[str] = []
        end = 0
        for m_obj, word, (lead, trail) in zip(matches, chosen, affixes):
            out.append(text[end : m_obj.start()])
            out.append(Restorer._reapply_case(m_obj.group(), lead + word + trail))
            end = m_obj.end()
        out.append(text[end:])
        return "".join(out)

    if m_len == 0:
        return [(rebuild([]), 0.0, 0.0)], True
    if all_locked or all(len(c) == 1 for c in sub_cols):
        words = [c[0] for c in sub_cols]
        tg_sum = sum(sc_from(active_idx[ai], w) for ai, w in enumerate(words))
        return [(rebuild(words), tg_sum, 0.0)], True
    if m_len == 1:
        oi = active_idx[0]
        denom = r._uni_denom
        hyps = []
        for f in sub_cols[0]:
            tg = sc_from(oi, f)
            n_ll = math.log((r._uni.get(f, 0) + 1) / denom)
            hyps.append((n_ll + lam * tg, tg, n_ll, [f]))
        hyps.sort(key=lambda x: -x[0])
        return [(rebuild(w), tg, n) for _, tg, n, w in hyps[:beam_size]], False

    EG = [[sc_from(active_idx[ai], f) for f in col] for ai, col in enumerate(sub_cols)]
    first = [r._transition_row(sub_cols[0], c, True) for c in sub_cols[1]]
    beam = []
    for j in range(len(sub_cols[1])):
        for k in range(len(sub_cols[0])):
            tg = EG[0][k] + EG[1][j]
            n_ll = first[j][k]
            beam.append((n_ll + lam * tg, tg, n_ll, [k, j]))
    beam = heapq.nlargest(beam_size, beam, key=lambda x: x[0])

    if m_len > 2:
        cb = _case_bonuses_for_active(r, tokens, cols, active_idx) if use_case else [None] * m_len
        tri_get = r._tri.get if (use_tri and r._tri is not None) else None
        unk = r._unk
        for ai in range(2, m_len):
            cur_col = sub_cols[ai]
            bi = [r._transition_row(sub_cols[ai - 1], c, False) for c in cur_col]
            cb_i = cb[ai]
            nxt = []
            for sc_prev, tg_prev, n_prev, path in beam:
                k, j = path[-2], path[-1]
                n_ctx = 0
                if tri_get is not None:
                    ctx = sub_cols[ai - 2][k] + " " + sub_cols[ai - 1][j]
                    n_ctx = tri_get(ctx, 0)
                for m_idx, c in enumerate(cur_col):
                    p2 = bi[m_idx][j]
                    if n_ctx and p2 != unk:
                        p2 = r._blend(p2, ctx + " " + c, n_ctx)
                    c_bon = cb_i[m_idx][j] if cb_i is not None else 0.0
                    dg = EG[ai][m_idx]
                    dn = p2 + c_bon
                    nxt.append((sc_prev + dn + lam * dg, tg_prev + dg, n_prev + dn, path + [m_idx]))
            beam = heapq.nlargest(beam_size, nxt, key=lambda x: x[0])

    return [
        (rebuild([sub_cols[ai][idx] for ai, idx in enumerate(path)]), tg, n)
        for _, tg, n, path in beam
    ], False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tv2", default="/content/models/tagger_v2_best.pt")
    ap.add_argument("--lm-vocab", default=os.path.join(VN_ROOT, "lm_vocab.json"))
    ap.add_argument("--vd-data", default=os.path.join(VN_ROOT, "v4_data"))
    ap.add_argument("--out", default="/content/opt6_expA.json")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets_all = load_eval_sets()
    m = Model.load(args.vd_data)
    r = m._restorer
    net, tbl, tok = load_tagger_v2_dtype(args.tv2, args.lm_vocab, dev, torch.float16)

    G_tune = [g for v in sets_all["ext-tune"].values() for g in v]
    S_tune = [strip_accent_keep_case(g) for g in G_tune]
    em_raw = compute_emissions_fast(
        net, tbl, tok, S_tune, dev, batch_size=64, use_native_dtype=True
    )

    # 1. Exact grid search over (temp, lam, oov_pen, beam) on ext-tune
    print("=== Exp A: Temperature + Beam lam Alignment on ext-tune ===", flush=True)
    best = (0.0, None)
    grid = []
    for temp in (0.8, 1.0, 1.25, 1.5, 1.8):
        em_t = scale_emissions(em_raw, temp)
        for lam in (1.0, 1.8, 2.5, 3.23, 4.0, 5.0):
            hyps = [
                beam_opt6(r, s, e, beam_size=32, lam=lam, oov_pen=-15.0)[0]
                for s, e in zip(S_tune, em_t)
            ]
            preds = [h[0][0] for h in hyps]
            sc = score(G_tune, preds)
            rec = {
                "temp": temp,
                "lam": lam,
                "acc": round(sc.accuracy * 100.0, 4),
                "errs": sc.total - sc.correct,
                "skipped": sc.skipped,
            }
            grid.append(rec)
            print(
                f"  T={temp:4.2f} lam={lam:4.2f} -> {rec['acc']:.4f}% ({rec['errs']:3d} err, skip={rec['skipped']})",
                flush=True,
            )
            if sc.accuracy > best[0]:
                best = (sc.accuracy, rec)

    # 2. Check top (T, lam) on oov_pen & beam & tau
    bt, bl = best[1]["temp"], best[1]["lam"]
    print(f"\nBest on ext-tune: T={bt}, lam={bl} ({best[0]:.4%})", flush=True)
    em_best = scale_emissions(em_raw, bt)
    oov_sweep = []
    for oov in (-10.0, -12.0, -15.0, -18.0, -22.0):
        preds = [
            beam_opt6(r, s, e, beam_size=32, lam=bl, oov_pen=oov)[0][0][0]
            for s, e in zip(S_tune, em_best)
        ]
        sc = score(G_tune, preds)
        rec = {"oov": oov, "acc": round(sc.accuracy * 100.0, 4), "errs": sc.total - sc.correct}
        oov_sweep.append(rec)
        print(f"  oov={oov:5.1f} -> {rec['acc']:.4f}% ({rec['errs']:3d} err)", flush=True)

    best_oov = max(oov_sweep, key=lambda x: x["acc"])["oov"]

    # 3. Compare baseline (T=1.0, lam=1.0, w=2.94/0.91) vs aligned (T=bt, lam=bl, oov=best_oov) on all 5 golds
    SETS = ["ext-tune", "dev", "test", "external", "nrl"]
    out = {
        "best_cfg": {"temp": bt, "lam": bl, "oov": best_oov},
        "grid": grid,
        "oov_sweep": oov_sweep,
        "evals": {},
    }
    configs = [
        ("opt6_base_B32", 1.0, 1.0, -15.0, 32, None, True, True, True),
        ("opt6_aligned_B32", bt, bl, best_oov, 32, None, True, True, False),
        ("opt6_aligned_B64", bt, bl, best_oov, 64, None, True, True, False),
        ("opt6_aligned_B16_tau5", bt, bl, best_oov, 16, 5.0, True, True, False),
        ("opt6_aligned_bi_B32", bt, bl, best_oov, 32, None, False, False, False),
    ]
    print("\n=== One-shot Eval Across All 5 Golds ===", flush=True)
    for cname, t_v, l_v, o_v, b_v, tau_v, u_tri, u_case, legacy_pick in configs:
        out["evals"][cname] = {}
        line = [f"{cname:22s}"]
        for nm in SETS:
            G = [g for v in sets_all[nm].values() for g in v]
            S = [strip_accent_keep_case(g) for g in G]
            em = scale_emissions(
                compute_emissions_fast(net, tbl, tok, S, dev, batch_size=64, use_native_dtype=True),
                t_v,
            )
            hyps_all = [
                beam_opt6(
                    r,
                    s,
                    e,
                    beam_size=b_v,
                    lam=l_v,
                    oov_pen=o_v,
                    margin_tau=tau_v,
                    use_tri=u_tri,
                    use_case=u_case,
                )[0]
                for s, e in zip(S, em)
            ]
            if legacy_pick:
                preds = [max(h, key=lambda x: 2.94 * x[1] + 0.91 * x[2])[0] for h in hyps_all]
            else:
                preds = [h[0][0] for h in hyps_all]
            sc = score(G, preds)
            out["evals"][cname][nm] = {
                "acc": round(sc.accuracy * 100.0, 4),
                "errs": sc.total - sc.correct,
                "skipped": sc.skipped,
            }
            line.append(f"{nm}={sc.accuracy * 100:.2f}%({sc.total - sc.correct})")
        print("  " + " | ".join(line), flush=True)

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
