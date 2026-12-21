"""Option 8a-Lite benchmark: S1 (fp16/chunked-CE/gating/beam), S2 (v4 variants), and one-shot eval.

Runs 100% remotely on Colab VMs. Zero tracked repo edits.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

VN_ROOT = os.environ.get("VN_ROOT", "/content/repo")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neural"))
sys.path.insert(0, VN_ROOT)

from eval_v2 import _case_bonuses_for_active, load_eval_sets, make_union_cols
from lm_model import AccentedLM
from lm_tok import BOS_ID, EOS_ID, PAD_ID, LMTokenizer
from rescore import (
    _hyp_token_matches,
    build_feature_matrices,
    fit_weights_smooth_adam,
    score_subset,
)
from tagger_v2 import K_MAX, TaggerV2, build_tagger_tables

from vndiacritics.model import Model
from vndiacritics.normalize import nfc, strip_accent, strip_accent_keep_case, to_old_tone_style
from vndiacritics.restore import Restorer

# Default Stage 3 locked weights for Option 8a: [tv2, ng, l2r_tok, l2r_case, r2l_tok, r2l_case]
W_OPT8_DEFAULT = np.array([1.62, 1.06, 1.35, 1.05, 1.38, 0.95], dtype=np.float64)


def proc_mem_mb() -> tuple[float, float]:
    """Return (VmRSS_MB, VmHWM_MB) on Linux, else (0.0, 0.0)."""
    rss = hwm = 0.0
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss, hwm


def cuda_mem_mb(dev: torch.device) -> tuple[float, float, float]:
    if dev.type != "cuda":
        return 0.0, 0.0, 0.0
    return (
        torch.cuda.memory_allocated(dev) / (1024.0**2),
        torch.cuda.max_memory_allocated(dev) / (1024.0**2),
        torch.cuda.memory_reserved(dev) / (1024.0**2),
    )


def load_tagger_v2_dtype(
    ckpt_path: str, lm_vocab_path: str, dev: torch.device, dtype: torch.dtype
) -> tuple[TaggerV2, dict, LMTokenizer]:
    cfg_path = ckpt_path + ".json"
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8")) if Path(cfg_path).exists() else {}
    tbl = build_tagger_tables(lm_vocab_path, K_MAX)
    tok = LMTokenizer(lm_vocab_path)
    net = TaggerV2(
        n_keys=tbl["n_keys"],
        n_forms=tbl["n_forms"],
        cand=tbl["cand"],
        d=int(cfg.get("d", 512)),
        layers=int(cfg.get("layers", 8)),
        heads=int(cfg.get("heads", 8)),
        d_ff=int(cfg.get("d_ff", 1536)),
        max_len=int(cfg.get("max_len", 256)),
        dropout=0.0,
    )
    sd = torch.load(ckpt_path, map_location="cpu")
    net.load_state_dict({k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()})
    net = net.to(device=dev, dtype=dtype)
    net.eval()
    return net, tbl, tok


def load_lm_dtype(
    ckpt_path: str, vocab_path: str, dev: torch.device, dtype: torch.dtype
) -> tuple[AccentedLM, LMTokenizer, bool, str, int]:
    tok = LMTokenizer(vocab_path)
    cfg_path = ckpt_path + ".json"
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8")) if Path(cfg_path).exists() else {}
    reverse = bool(cfg.get("reverse", False))
    d = int(cfg.get("d", 512))
    layers = int(cfg.get("layers", 8))
    heads = int(cfg.get("heads", 8))
    d_ff = int(cfg.get("d_ff", 1536))
    max_len = int(cfg.get("max_len", 256))
    lm = AccentedLM(
        vocab_size=tok.vocab_size,
        d=d,
        layers=layers,
        heads=heads,
        d_ff=d_ff,
        max_len=max_len,
        dropout=0.0,
    )
    sd = torch.load(ckpt_path, map_location="cpu")
    lm.load_state_dict({k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()})
    lm = lm.to(device=dev, dtype=dtype)
    lm.eval()
    return lm, tok, reverse, Path(ckpt_path).stem, d


@torch.no_grad()
def score_lm_chunked(
    lm: AccentedLM,
    toks: torch.Tensor,
    cases: torch.Tensor,
    pad_id: int = 0,
    alpha_min_id: int = 24,
    chunk_rows: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (ll_tok, ll_case) without materializing full [B, T, V] fp32 logits."""
    h = lm.hidden(toks[:, :-1], cases[:, :-1])  # [B, T-1, D]
    tgt_t = toks[:, 1:]
    tgt_c = cases[:, 1:]
    B, Tm1, D = h.shape
    h_flat = h.reshape(-1, D)
    tgt_flat = tgt_t.reshape(-1)
    n_rows = h_flat.shape[0]
    w_emb = lm.tok_emb.weight  # [V, D]
    nll_tok = torch.empty(n_rows, dtype=torch.float32, device=h.device)
    for st in range(0, n_rows, chunk_rows):
        en = min(st + chunk_rows, n_rows)
        logits_c = F.linear(h_flat[st:en], w_emb)
        nll_tok[st:en] = F.cross_entropy(
            logits_c.float(), tgt_flat[st:en], ignore_index=pad_id, reduction="none"
        )
    nll_tok = nll_tok.view(B, Tm1)
    ll_tok = (-nll_tok * (tgt_t != pad_id)).sum(dim=1)

    tgt_tok_emb = lm.tok_emb(tgt_t)
    logits_case = lm.case_head(F.silu(lm.case_proj(h) + lm.tok_case_proj(tgt_tok_emb)))
    nll_case = F.cross_entropy(
        logits_case.float().reshape(-1, 4), tgt_c.reshape(-1), reduction="none"
    ).view(B, Tm1)
    case_mask = (tgt_t >= alpha_min_id) & (tgt_c < 3)
    ll_case = (-nll_case * case_mask).sum(dim=1)
    return ll_tok, ll_case


@torch.no_grad()
def compute_emissions_fast(
    net: TaggerV2,
    tbl: dict,
    tok: LMTokenizer,
    srcs: list[str],
    dev: torch.device,
    batch_size: int = 64,
    use_native_dtype: bool = True,
) -> list[list[dict[str, float] | None]]:
    split = Restorer._split_punct
    pids = tok.punct_ids
    key_to_kid = tbl["key_to_kid"]
    rows = tbl["rows"]
    alpha_min = tbl["alpha_min_id"]
    out: list[list[dict[str, float] | None]] = []

    enc_all = []
    for s in srcs:
        word_toks = s.split()
        keys = [BOS_ID]
        cases = [3]
        word_pos: list[int | None] = []
        for raw in word_toks:
            lead, core, trail = split(raw)
            for ch in lead:
                pid = pids.get(ch)
                if pid is not None:
                    keys.append(pid)
                    cases.append(3)
            if core:
                c_nfc = nfc(core)
                if not any(ch.isalpha() for ch in c_nfc):
                    keys.append(4)
                    cases.append(3)
                    word_pos.append(None)
                else:
                    low = c_nfc.lower()
                    cs = (
                        0
                        if low == c_nfc
                        else (
                            2
                            if c_nfc.isupper() and len(c_nfc) > 1
                            else (1 if c_nfc[0].isupper() else 3)
                        )
                    )
                    sk = strip_accent(to_old_tone_style(low))
                    kid = key_to_kid.get(sk)
                    if kid is None:
                        keys.append(3)
                        cases.append(cs)
                        word_pos.append(None)
                    else:
                        word_pos.append(len(keys))
                        keys.append(kid)
                        cases.append(cs)
            else:
                word_pos.append(None)
            for ch in trail:
                pid = pids.get(ch)
                if pid is not None:
                    keys.append(pid)
                    cases.append(3)
        keys.append(EOS_ID)
        cases.append(3)
        enc_all.append((keys[: net.max_len], cases[: net.max_len], word_pos))

    for s in range(0, len(enc_all), batch_size):
        chunk = enc_all[s : s + batch_size]
        max_l = max(len(k) for k, _, _ in chunk)
        kk = torch.full((len(chunk), max_l), PAD_ID, dtype=torch.long)
        cc = torch.full((len(chunk), max_l), 3, dtype=torch.long)
        for i, (k, c, _) in enumerate(chunk):
            kk[i, : len(k)] = torch.tensor(k, dtype=torch.long)
            cc[i, : len(c)] = torch.tensor(c, dtype=torch.long)
        kk_d = kk.to(dev)
        cc_d = cc.to(dev)
        pos = torch.arange(max_l, device=dev).unsqueeze(0).expand(len(chunk), max_l)
        attn_mask = (kk_d != PAD_ID)[:, None, None, :].expand(len(chunk), 1, max_l, max_l)
        eye = torch.eye(max_l, dtype=torch.bool, device=dev).view(1, 1, max_l, max_l)
        if use_native_dtype:
            logits = net(kk_d, cc_d, pos=pos, attn_mask=attn_mask | eye)
        else:
            with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                logits = net(kk_d, cc_d, pos=pos, attn_mask=attn_mask | eye)
        lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        for i, (k, _, wpos) in enumerate(chunk):
            row: list[dict[str, float] | None] = []
            for p in wpos:
                if p is None or p >= len(k):
                    row.append(None)
                    continue
                kid = k[p]
                if kid < alpha_min:
                    row.append(None)
                    continue
                forms_list = rows[kid]
                row.append({f: float(lp[i, p, j]) for j, f in enumerate(forms_list)})
            out.append(row)
    return out


def top_margin(em_dict: dict[str, float]) -> tuple[str, float]:
    """Return (top1_form, logp1 - logp2)."""
    best_f = ""
    best1 = -1e9
    best2 = -1e9
    for f, lp in em_dict.items():
        if lp > best1:
            best2 = best1
            best1 = lp
            best_f = f
        elif lp > best2:
            best2 = lp
    if best2 < -1e8:
        return best_f, 1e9
    return best_f, best1 - best2


def greedy_from_em(S: list[str], em_list: list[list[dict[str, float] | None]]) -> list[str]:
    out = []
    for s_txt, e_row in zip(S, em_list):
        words = []
        for i, tk in enumerate(s_txt.split()):
            ld, _, tr = Restorer._split_punct(tk)
            if i < len(e_row) and e_row[i]:
                bf = max(e_row[i], key=e_row[i].get)
                words.append(Restorer._reapply_case(tk, ld + bf + tr))
            else:
                words.append(tk)
        out.append(" ".join(words))
    return out


def beam_hypotheses_gated(
    r: Restorer | None,
    text: str,
    em_gen: list[dict[str, float] | None],
    beam_size: int = 16,
    k_max: int = 16,
    cap: int = 20,
    oov_pen: float = -15.0,
    lam: float = 1.0,
    margin_tau: float | None = None,
    use_tri: bool = True,
    use_case: bool = True,
    ng_weight: float = 1.0,
) -> tuple[list[tuple[str, list[float], float]], bool]:
    """Generate beam hypotheses with optional token-level locking (margin_tau) and optional v4.

    If margin_tau is set, any word whose tagger margin (log p1 - log p2) > margin_tau is locked
    to its top-1 form. If ALL words are locked, returns single greedy hypothesis and fast_path=True.
    If r is None (v4-free), builds beam directly from TaggerV2 top-K emissions.
    """
    if not text.strip():
        return [(text, [0.0], 0.0)], True

    matches = list(re.finditer(r"\S+", text))
    tokens = [m.group() for m in matches]

    if r is not None:
        cols, affixes = make_union_cols(r, tokens, em_gen, k_max=k_max, cap=cap)
    else:
        cols = []
        affixes = []
        for i, tk in enumerate(tokens):
            ld, cr, tr = Restorer._split_punct(tk)
            affixes.append((ld, tr))
            if i < len(em_gen) and em_gen[i]:
                # Keep top k_max forms from TaggerV2
                sorted_f = sorted(em_gen[i].items(), key=lambda kv: -kv[1])[:k_max]
                cols.append([f for f, _ in sorted_f])
            elif not cr or not any(ch.isalpha() for ch in cr):
                cols.append([""])
            else:
                cols.append([cr.lower()])

    # Token-level confidence locking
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
            # Keep only candidates within margin_tau of best tagger score (always keep top-1)
            if i < len(em_gen) and em_gen[i]:
                best_lp = max(em_gen[i].values())
                kept = [f for f in col if em_gen[i].get(f, oov_pen) >= best_lp - margin_tau]
                if not kept:
                    kept = [max(em_gen[i], key=em_gen[i].get)]
                new_cols.append(kept)
            else:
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
        return [(rebuild([]), [0.0], 0.0)], True

    # Fast path: every word has 1 candidate
    if all_locked or all(len(c) == 1 for c in sub_cols):
        words = [c[0] for c in sub_cols]
        tg_sum = sum(sc_from(active_idx[ai], w) for ai, w in enumerate(words))
        return [(rebuild(words), [tg_sum], 0.0)], True

    # v4-free beam: pure TaggerV2 product beam
    if r is None or ng_weight == 0.0:
        beam_v = [(0.0, [])]
        for ai, col in enumerate(sub_cols):
            oi = active_idx[ai]
            if len(col) == 1:
                f = col[0]
                dg = sc_from(oi, f)
                beam_v = [(s + dg, p + [f]) for s, p in beam_v]
            else:
                nxt = []
                for s, p in beam_v:
                    for f in col:
                        nxt.append((s + sc_from(oi, f), p + [f]))
                beam_v = heapq.nlargest(beam_size, nxt, key=lambda x: x[0])
        return [(rebuild(p), [s], 0.0) for s, p in beam_v], False

    if m_len == 1:
        oi = active_idx[0]
        uni_denom = r._uni_denom
        hyps = []
        for f in sub_cols[0]:
            tg = sc_from(oi, f)
            n_ll = math.log((r._uni.get(f, 0) + 1) / uni_denom)
            hyps.append((n_ll + lam * tg, [tg], n_ll, [f]))
        hyps.sort(key=lambda x: -x[0])
        return [(rebuild(w), ts, n) for _, ts, n, w in hyps[:beam_size]], False

    EG = [[sc_from(active_idx[ai], f) for f in col] for ai, col in enumerate(sub_cols)]
    first = [r._transition_row(sub_cols[0], c, True) for c in sub_cols[1]]
    beam: list[tuple[float, float, float, list[int]]] = []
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
            for sc_prev, ts_prev, n_prev, path in beam:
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
                    nxt.append((sc_prev + dn + lam * dg, ts_prev + dg, n_prev + dn, path + [m_idx]))
            beam = heapq.nlargest(beam_size, nxt, key=lambda x: x[0])

    return [
        (rebuild([sub_cols[ai][idx] for ai, idx in enumerate(path)]), [ts], n)
        for _, ts, n, path in beam
    ], False


@torch.no_grad()
def score_lm_features_fast(
    lm: AccentedLM,
    tok: LMTokenizer,
    reverse: bool,
    all_hyps: list[list[tuple[str, list[float], float]]],
    dev: torch.device,
    batch_size: int = 64,
    chunked_ce: bool = True,
    use_native_dtype: bool = True,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, int]:
    """Return (features, scored_sents, total_hyps_scored)."""
    flat_texts: list[str] = []
    sent_slices: list[tuple[int, int] | None] = []
    scored_sents = 0
    for hyps in all_hyps:
        if len(hyps) <= 1:
            sent_slices.append(None)
            continue
        scored_sents += 1
        st = len(flat_texts)
        for h in hyps:
            flat_texts.append(h[0])
        sent_slices.append((st, len(flat_texts)))

    flat_tok = np.zeros(len(flat_texts), dtype=np.float64)
    flat_case = np.zeros(len(flat_texts), dtype=np.float64)
    if flat_texts:
        encoded = [tok.encode(t, add_bos_eos=True) for t in flat_texts]
        if reverse:
            encoded = [(t[::-1], c[::-1]) for t, c in encoded]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
        for s in range(0, len(order), batch_size):
            idxs = order[s : s + batch_size]
            max_l = min(max(len(encoded[i][0]) for i in idxs), lm.max_len)
            tk = torch.full((len(idxs), max_l), PAD_ID, dtype=torch.long)
            cs = torch.full((len(idxs), max_l), 3, dtype=torch.long)
            for bi, orig_i in enumerate(idxs):
                t_ids, c_ids = encoded[orig_i]
                m = min(len(t_ids), max_l)
                tk[bi, :m] = torch.tensor(t_ids[:m], dtype=torch.long)
                cs[bi, :m] = torch.tensor(c_ids[:m], dtype=torch.long)
            tk_d = tk.to(dev)
            cs_d = cs.to(dev)
            if use_native_dtype:
                if chunked_ce:
                    ll_t, ll_c = score_lm_chunked(lm, tk_d, cs_d)
                else:
                    ll_t, ll_c = lm.score_sequences(tk_d, cs_d)
            else:
                with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                    if chunked_ce:
                        ll_t, ll_c = score_lm_chunked(lm, tk_d, cs_d)
                    else:
                        ll_t, ll_c = lm.score_sequences(tk_d, cs_d)
            lt_np = ll_t.cpu().numpy()
            lc_np = ll_c.cpu().numpy()
            for bi, orig_i in enumerate(idxs):
                flat_tok[orig_i] = float(lt_np[bi])
                flat_case[orig_i] = float(lc_np[bi])

    out = []
    for hyps, sl in zip(all_hyps, sent_slices):
        if sl is None:
            out.append((np.zeros(len(hyps)), np.zeros(len(hyps))))
        else:
            st, en = sl
            out.append((flat_tok[st:en], flat_case[st:en]))
    return out, scored_sents, len(flat_texts)


def measure_shared_prefix_ratio(tok: LMTokenizer, all_hyps, reverse: bool) -> float:
    """Estimate fraction of LM token steps shareable across beam hypotheses."""
    tot = 0
    shared = 0
    for hyps in all_hyps:
        if len(hyps) <= 1:
            continue
        seqs = [tok.encode(h[0], add_bos_eos=True)[0] for h in hyps]
        if reverse:
            seqs = [s[::-1] for s in seqs]
        min_l = min(len(s) for s in seqs)
        pref = 0
        for p in range(min_l):
            v = seqs[0][p]
            if all(s[p] == v for s in seqs[1:]):
                pref += 1
            else:
                break
        tot += sum(len(s) for s in seqs)
        shared += pref * (len(seqs) - 1)
    return (shared / tot) if tot else 0.0


def run_b1_latency(
    net_tv2,
    tbl_tv2,
    tok_tv2,
    r,
    lm_l2r,
    tok_l2r,
    rev_l2r,
    lm_r2l,
    tok_r2l,
    rev_r2l,
    S_sub: list[str],
    dev: torch.device,
    w_vec: np.ndarray,
    beam_size: int,
    margin_tau: float | None,
    use_tri: bool,
    use_case: bool,
) -> dict:
    """Measure real-time single-sentence (batch=1) latency percentiles."""
    lat_ms = []
    fast_cnt = 0
    for s in S_sub:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        em2 = compute_emissions_fast(net_tv2, tbl_tv2, tok_tv2, [s], dev, batch_size=1)
        hyps, is_fast = beam_hypotheses_gated(
            r,
            s,
            em2[0],
            beam_size=beam_size,
            margin_tau=margin_tau,
            use_tri=use_tri,
            use_case=use_case,
        )
        if is_fast:
            fast_cnt += 1
        else:
            lf1, _, _ = score_lm_features_fast(
                lm_l2r, tok_l2r, rev_l2r, [hyps], dev, batch_size=max(len(hyps), 1)
            )
            lf2, _, _ = score_lm_features_fast(
                lm_r2l, tok_r2l, rev_r2l, [hyps], dev, batch_size=max(len(hyps), 1)
            )
            mats, _ = build_feature_matrices([hyps], ["tv2"], [lf1, lf2], ["l2r", "r2l"])
            _ = int(np.argmax(mats[0] @ w_vec))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(lat_ms)
    return {
        "n": len(S_sub),
        "fast_pct": 100.0 * fast_cnt / max(len(S_sub), 1),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


def eval_config(
    G: list[str],
    S: list[str],
    net_tv2,
    tbl_tv2,
    tok_tv2,
    r,
    lm_l2r,
    tok_l2r,
    rev_l2r,
    lm_r2l,
    tok_r2l,
    rev_r2l,
    dev: torch.device,
    w_vec: np.ndarray,
    beam_size: int = 16,
    margin_tau: float | None = None,
    use_tri: bool = True,
    use_case: bool = True,
    batch_size: int = 64,
    chunked_ce: bool = True,
    use_native_dtype: bool = True,
    em2_cached=None,
) -> tuple[dict, list[tuple[str, list[float], float]]]:
    n = len(S)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize()

    if em2_cached is None:
        t0 = time.perf_counter()
        em2 = compute_emissions_fast(
            net_tv2,
            tbl_tv2,
            tok_tv2,
            S,
            dev,
            batch_size=batch_size,
            use_native_dtype=use_native_dtype,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_em2 = (time.perf_counter() - t0) * 1000.0 / n
    else:
        em2 = em2_cached
        t_em2 = 0.0

    t0 = time.perf_counter()
    all_hyps = []
    fast_cnt = 0
    for s, e2 in zip(S, em2):
        hyps, is_fast = beam_hypotheses_gated(
            r, s, e2, beam_size=beam_size, margin_tau=margin_tau, use_tri=use_tri, use_case=use_case
        )
        all_hyps.append(hyps)
        if is_fast:
            fast_cnt += 1
    t_beam = (time.perf_counter() - t0) * 1000.0 / n

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    lf1, _sc_sents, n_hyps_l2r = score_lm_features_fast(
        lm_l2r,
        tok_l2r,
        rev_l2r,
        all_hyps,
        dev,
        batch_size=batch_size,
        chunked_ce=chunked_ce,
        use_native_dtype=use_native_dtype,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_l2r = (time.perf_counter() - t0) * 1000.0 / n

    t0 = time.perf_counter()
    lf2, _, _ = score_lm_features_fast(
        lm_r2l,
        tok_r2l,
        rev_r2l,
        all_hyps,
        dev,
        batch_size=batch_size,
        chunked_ce=chunked_ce,
        use_native_dtype=use_native_dtype,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_r2l = (time.perf_counter() - t0) * 1000.0 / n

    mats, _ = build_feature_matrices(all_hyps, ["tv2"], [lf1, lf2], ["l2r", "r2l"])
    sc, _ = score_subset(G, all_hyps, mats, w_vec, list(range(n)))
    va, vp, vr = cuda_mem_mb(dev)
    rss, hwm = proc_mem_mb()
    avg_beam = float(np.mean([len(h) for h in all_hyps]))

    info = {
        "acc": round(sc.accuracy * 100.0, 4),
        "correct": sc.correct,
        "total": sc.total,
        "errs": sc.total - sc.correct,
        "skipped": sc.skipped,
        "fast_pct": round(100.0 * fast_cnt / n, 2),
        "avg_beam": round(avg_beam, 2),
        "n_hyps_lm": n_hyps_l2r,
        "t_em2_ms": round(t_em2, 3),
        "t_beam_ms": round(t_beam, 3),
        "t_l2r_ms": round(t_l2r, 3),
        "t_r2l_ms": round(t_r2l, 3),
        "t_total_ms": round(t_em2 + t_beam + t_l2r + t_r2l, 3),
        "vram_alloc_mb": round(va, 1),
        "vram_peak_mb": round(vp, 1),
        "vram_res_mb": round(vr, 1),
        "rss_mb": round(rss, 1),
        "hwm_mb": round(hwm, 1),
    }
    return info, all_hyps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("s1", "s2", "eval"), required=True)
    ap.add_argument("--tv2", default="/content/models/tagger_v2_best.pt")
    ap.add_argument("--l2r", default="/content/models/lm_l2r_best.pt")
    ap.add_argument("--r2l", default="/content/models/lm_r2l_best.pt")
    ap.add_argument("--lm-vocab", default=os.path.join(VN_ROOT, "lm_vocab.json"))
    ap.add_argument("--vd-data", default=os.path.join(VN_ROOT, "v4_data"))
    ap.add_argument("--sets", default="ext-tune,dev,test,external,nrl")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--no-tri", action="store_true")
    ap.add_argument("--no-case", action="store_true")
    ap.add_argument("--no-v4", action="store_true")
    ap.add_argument("--weights", default="")
    ap.add_argument("--out", default="/content/results.json")
    ap.add_argument("--b1-n", type=int, default=200)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w_vec = (
        np.array([float(x) for x in args.weights.split(",")], dtype=np.float64)
        if args.weights
        else W_OPT8_DEFAULT
    )
    sets_all = load_eval_sets()

    out_data: dict = {"task": args.task, "device": str(dev), "results": {}}
    rss0, _ = proc_mem_mb()
    print(f"[mem] start rss={rss0:.1f} MB dev={dev}", flush=True)

    # Measure v4 load
    r = None
    t_v4_load = 0.0
    if not args.no_v4:
        t0 = time.perf_counter()
        m = Model.load(args.vd_data)
        r = m._restorer
        t_v4_load = time.perf_counter() - t0
    rss_v4, _ = proc_mem_mb()
    print(
        f"[load] v4={t_v4_load:.2f}s rss={rss_v4:.1f} MB (delta={rss_v4 - rss0:.1f} MB)", flush=True
    )
    out_data["load_v4_s"] = round(t_v4_load, 3)
    out_data["rss_after_v4_mb"] = round(rss_v4, 1)

    if args.task == "s1":
        G = [g for v in sets_all["ext-tune"].values() for g in v]
        S = [strip_accent_keep_case(g) for g in G]

        # 1. Baseline fp32 (no chunked CE) vs native fp16 (chunked CE)
        print("\n=== S1a: fp32 vs fp16 + chunked CE ===", flush=True)
        for label, dtype, chunked in [
            ("fp32_full_ce", torch.float32, False),
            ("fp16_chunked_ce", torch.float16, True),
        ]:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            n_tv2, tbl_tv2, tok_tv2 = load_tagger_v2_dtype(args.tv2, args.lm_vocab, dev, dtype)
            n_l2r, tok_l2r, rev_l2r, _, _ = load_lm_dtype(args.l2r, args.lm_vocab, dev, dtype)
            n_r2l, tok_r2l, rev_r2l, _, _ = load_lm_dtype(args.r2l, args.lm_vocab, dev, dtype)
            t_load = time.perf_counter() - t0
            va_load, _, _ = cuda_mem_mb(dev)
            # Warmup
            _ = compute_emissions_fast(
                n_tv2, tbl_tv2, tok_tv2, S[:32], dev, batch_size=32, use_native_dtype=True
            )
            info, hyps_base = eval_config(
                G,
                S,
                n_tv2,
                tbl_tv2,
                tok_tv2,
                r,
                n_l2r,
                tok_l2r,
                rev_l2r,
                n_r2l,
                tok_r2l,
                rev_r2l,
                dev,
                W_OPT8_DEFAULT,
                beam_size=16,
                margin_tau=None,
                chunked_ce=chunked,
                use_native_dtype=True,
            )
            info["load_models_s"] = round(t_load, 3)
            info["vram_static_mb"] = round(va_load, 1)
            out_data["results"][f"precision_{label}"] = info
            print(
                f"  {label:18s}: acc={info['acc']:.4f}% ms={info['t_total_ms']:.2f} vram_static={va_load:.1f}MB vram_peak={info['vram_peak_mb']:.1f}MB",
                flush=True,
            )
            if label == "fp32_full_ce":
                del n_tv2, n_l2r, n_r2l
            else:
                # Keep fp16 models for S1b sweep
                net_tv2, lm_l2r, lm_r2l = n_tv2, n_l2r, n_r2l
                pref_l2r = measure_shared_prefix_ratio(tok_l2r, hyps_base, rev_l2r)
                pref_r2l = measure_shared_prefix_ratio(tok_r2l, hyps_base, rev_r2l)
                out_data["shared_prefix_l2r"] = round(pref_l2r, 4)
                out_data["shared_prefix_r2l"] = round(pref_r2l, 4)
                print(
                    f"  shared_prefix ratio (B=16): L2R={pref_l2r:.2%}, R2L={pref_r2l:.2%}",
                    flush=True,
                )

        # Cache TaggerV2 emissions for fast sweep
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        em2_all = compute_emissions_fast(
            net_tv2, tbl_tv2, tok_tv2, S, dev, batch_size=64, use_native_dtype=True
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_em2_ref = (time.perf_counter() - t0) * 1000.0 / len(S)
        out_data["t_em2_ref_ms"] = round(t_em2_ref, 3)

        # 2. Sweep beam B and token-lock margin tau
        print(
            f"\n=== S1b: Sweep margin_tau & beam B (fp16, chunked CE, t_em2={t_em2_ref:.2f}ms/s) ===",
            flush=True,
        )
        sweep_grid = [
            (16, None),
            (12, None),
            (8, None),
            (4, None),
            (16, 8.0),
            (16, 6.0),
            (16, 5.0),
            (16, 4.0),
            (16, 3.0),
            (16, 2.0),
            (8, 6.0),
            (8, 5.0),
            (8, 4.0),
            (8, 3.0),
            (4, 5.0),
            (4, 4.0),
        ]
        for b, tau in sweep_grid:
            info, _ = eval_config(
                G,
                S,
                net_tv2,
                tbl_tv2,
                tok_tv2,
                r,
                lm_l2r,
                tok_l2r,
                rev_l2r,
                lm_r2l,
                tok_r2l,
                rev_r2l,
                dev,
                W_OPT8_DEFAULT,
                beam_size=b,
                margin_tau=tau,
                chunked_ce=True,
                use_native_dtype=True,
                em2_cached=em2_all,
            )
            info["t_em2_ms"] = round(t_em2_ref, 3)
            info["t_total_ms"] = round(
                t_em2_ref + info["t_beam_ms"] + info["t_l2r_ms"] + info["t_r2l_ms"], 3
            )
            key = f"B{b}_tau{'inf' if tau is None else tau}"
            out_data["results"][key] = info
            print(
                f"  {key:12s} | acc={info['acc']:.4f}% ({info['errs']:3d} err) | fast={info['fast_pct']:5.1f}% avgB={info['avg_beam']:4.1f} "
                f"| total={info['t_total_ms']:5.2f}ms (em={t_em2_ref:.2f} bm={info['t_beam_ms']:.2f} l2r={info['t_l2r_ms']:.2f} r2l={info['t_r2l_ms']:.2f})",
                flush=True,
            )

        # 3. Real-time b=1 latency for selected points
        print("\n=== S1c: Real-time single-sentence (batch=1) latency ===", flush=True)
        S_b1 = S[: args.b1_n]
        for b, tau in [(16, None), (16, 5.0), (8, 5.0), (8, 4.0), (4, 4.0)]:
            lat = run_b1_latency(
                net_tv2,
                tbl_tv2,
                tok_tv2,
                r,
                lm_l2r,
                tok_l2r,
                rev_l2r,
                lm_r2l,
                tok_r2l,
                rev_r2l,
                S_b1,
                dev,
                W_OPT8_DEFAULT,
                beam_size=b,
                margin_tau=tau,
                use_tri=True,
                use_case=True,
            )
            key = f"b1_B{b}_tau{'inf' if tau is None else tau}"
            out_data["results"][key] = lat
            print(
                f"  {key:16s}: fast={lat['fast_pct']:5.1f}% mean={lat['mean_ms']:.2f}ms p50={lat['p50_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms p99={lat['p99_ms']:.2f}ms",
                flush=True,
            )

    elif args.task == "s2":
        G = [g for v in sets_all["ext-tune"].values() for g in v]
        S = [strip_accent_keep_case(g) for g in G]

        t0 = time.perf_counter()
        net_tv2, tbl_tv2, tok_tv2 = load_tagger_v2_dtype(
            args.tv2, args.lm_vocab, dev, torch.float16
        )
        lm_l2r, tok_l2r, rev_l2r, _, _ = load_lm_dtype(args.l2r, args.lm_vocab, dev, torch.float16)
        lm_r2l, tok_r2l, rev_r2l, _, _ = load_lm_dtype(args.r2l, args.lm_vocab, dev, torch.float16)
        out_data["load_models_s"] = round(time.perf_counter() - t0, 3)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        em2_all = compute_emissions_fast(
            net_tv2, tbl_tv2, tok_tv2, S, dev, batch_size=64, use_native_dtype=True
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_em2_ref = (time.perf_counter() - t0) * 1000.0 / len(S)
        out_data["t_em2_ref_ms"] = round(t_em2_ref, 3)

        # Disk sizes of v4 components
        v4_dir = Path(args.vd_data)
        sizes = {}
        for f in ("uni.tsv", "bi.trie", "tri.trie", "case.trie"):
            p = v4_dir / f
            sizes[f] = round(p.stat().st_size / (1024.0**2), 2) if p.exists() else 0.0
        out_data["v4_disk_mb"] = sizes
        print(f"v4 disk sizes (MB): {sizes}", flush=True)

        # Measure RSS of each v4 variant via separate logical flags (and refit 5-fold CV weights for v4-free / no-tri)
        variants = [
            (
                "v4_full",
                r,
                True,
                True,
                sizes["uni.tsv"] + sizes["bi.trie"] + sizes["tri.trie"] + sizes["case.trie"],
            ),
            ("v4_no_tri", r, False, True, sizes["uni.tsv"] + sizes["bi.trie"] + sizes["case.trie"]),
            ("v4_bi_only", r, False, False, sizes["uni.tsv"] + sizes["bi.trie"]),
            ("v4_free_B16", None, False, False, 0.0),
            ("v4_free_B8", None, False, False, 0.0),
        ]
        rng = np.random.default_rng(42)
        folds = np.array_split(rng.permutation(len(S)), 5)
        all_idx = list(range(len(S)))
        print("\n=== S2: v4 Table Ablation on ext-tune (fp16, chunked CE) ===", flush=True)
        for vname, r_obj, u_tri, u_case, v4_mb in variants:
            b = 8 if vname == "v4_free_B8" else 16
            # First run with tau=None and refit weights (5-fold CV)
            info_raw, all_hyps = eval_config(
                G,
                S,
                net_tv2,
                tbl_tv2,
                tok_tv2,
                r_obj,
                lm_l2r,
                tok_l2r,
                rev_l2r,
                lm_r2l,
                tok_r2l,
                rev_r2l,
                dev,
                W_OPT8_DEFAULT,
                beam_size=b,
                margin_tau=None,
                use_tri=u_tri,
                use_case=u_case,
                em2_cached=em2_all,
            )
            lf1, _, _ = score_lm_features_fast(
                lm_l2r, tok_l2r, rev_l2r, all_hyps, dev, batch_size=64
            )
            lf2, _, _ = score_lm_features_fast(
                lm_r2l, tok_r2l, rev_r2l, all_hyps, dev, batch_size=64
            )
            mats, names = build_feature_matrices(all_hyps, ["tv2"], [lf1, lf2], ["l2r", "r2l"])
            tok_matches = _hyp_token_matches(G, all_hyps)
            mask = np.ones(len(names), dtype=bool)
            if r_obj is None:
                mask[names.index("ng")] = False
            w_fit, acc_fit = fit_weights_smooth_adam(
                G, all_hyps, tok_matches, mats, all_idx, mask, steps=200
            )
            cv_ok = cv_tot = 0
            for fi in range(5):
                va = folds[fi].tolist()
                tr = np.concatenate([folds[j] for j in range(5) if j != fi]).tolist()
                wf, _ = fit_weights_smooth_adam(G, all_hyps, tok_matches, mats, tr, mask, steps=120)
                sc_v, _ = score_subset(G, all_hyps, mats, wf, va)
                cv_ok += sc_v.correct
                cv_tot += sc_v.total
            info_raw["t_em2_ms"] = round(t_em2_ref, 3)
            info_raw["t_total_ms"] = round(
                t_em2_ref + info_raw["t_beam_ms"] + info_raw["t_l2r_ms"] + info_raw["t_r2l_ms"], 3
            )
            info_raw["v4_disk_mb"] = round(v4_mb, 2)
            info_raw["fit_acc"] = round(acc_fit * 100.0, 4)
            info_raw["cv_acc"] = round(100.0 * cv_ok / cv_tot, 4)
            info_raw["cv_errs"] = cv_tot - cv_ok
            info_raw["weights"] = [round(float(x), 3) for x in w_fit]
            out_data["results"][vname] = info_raw
            print(
                f"  {vname:14s} | v4={v4_mb:6.1f}MB | fit={info_raw['fit_acc']:.4f}% cv={info_raw['cv_acc']:.4f}% ({info_raw['cv_errs']} err) "
                f"| ms={info_raw['t_total_ms']:5.2f} (bm={info_raw['t_beam_ms']:.2f} l2r={info_raw['t_l2r_ms']:.2f} r2l={info_raw['t_r2l_ms']:.2f}) | w={info_raw['weights']}",
                flush=True,
            )

            # Also test tau=5.0 gating on each variant using its refit weights
            info_g, _ = eval_config(
                G,
                S,
                net_tv2,
                tbl_tv2,
                tok_tv2,
                r_obj,
                lm_l2r,
                tok_l2r,
                rev_l2r,
                lm_r2l,
                tok_r2l,
                rev_r2l,
                dev,
                w_fit,
                beam_size=b,
                margin_tau=5.0,
                use_tri=u_tri,
                use_case=u_case,
                em2_cached=em2_all,
            )
            info_g["t_em2_ms"] = round(t_em2_ref, 3)
            info_g["t_total_ms"] = round(
                t_em2_ref + info_g["t_beam_ms"] + info_g["t_l2r_ms"] + info_g["t_r2l_ms"], 3
            )
            out_data["results"][f"{vname}_tau5"] = info_g
            print(
                f"    + tau=5.0    | fast={info_g['fast_pct']:5.1f}% avgB={info_g['avg_beam']:4.1f} | acc={info_g['acc']:.4f}% ({info_g['errs']} err) | ms={info_g['t_total_ms']:5.2f}",
                flush=True,
            )

    elif args.task == "eval":
        t0 = time.perf_counter()
        net_tv2, tbl_tv2, tok_tv2 = load_tagger_v2_dtype(
            args.tv2, args.lm_vocab, dev, torch.float16
        )
        lm_l2r, tok_l2r, rev_l2r, _, _ = load_lm_dtype(args.l2r, args.lm_vocab, dev, torch.float16)
        lm_r2l, tok_r2l, rev_r2l, _, _ = load_lm_dtype(args.r2l, args.lm_vocab, dev, torch.float16)
        out_data["load_models_s"] = round(time.perf_counter() - t0, 3)
        va_load, _, _ = cuda_mem_mb(dev)
        rss_all, _ = proc_mem_mb()
        out_data["vram_static_mb"] = round(va_load, 1)
        out_data["rss_after_all_mb"] = round(rss_all, 1)
        print(
            f"[load] neural={out_data['load_models_s']:.2f}s vram_static={va_load:.1f}MB rss_all={rss_all:.1f}MB",
            flush=True,
        )

        # Warmup
        _ = compute_emissions_fast(net_tv2, tbl_tv2, tok_tv2, ["chao ban"] * 8, dev, batch_size=8)

        for nm in args.sets.split(","):
            G = [g for v in sets_all[nm].values() for g in v]
            S = [strip_accent_keep_case(g) for g in G]
            info, _ = eval_config(
                G,
                S,
                net_tv2,
                tbl_tv2,
                tok_tv2,
                r,
                lm_l2r,
                tok_l2r,
                rev_l2r,
                lm_r2l,
                tok_r2l,
                rev_r2l,
                dev,
                w_vec,
                beam_size=args.beam,
                margin_tau=args.tau,
                use_tri=(not args.no_tri),
                use_case=(not args.no_case),
            )
            if nm == "ext-tune":
                info["b1"] = run_b1_latency(
                    net_tv2,
                    tbl_tv2,
                    tok_tv2,
                    r,
                    lm_l2r,
                    tok_l2r,
                    rev_l2r,
                    lm_r2l,
                    tok_r2l,
                    rev_r2l,
                    S[: args.b1_n],
                    dev,
                    w_vec,
                    beam_size=args.beam,
                    margin_tau=args.tau,
                    use_tri=(not args.no_tri),
                    use_case=(not args.no_case),
                )
            out_data["results"][nm] = info
            print(
                f"  {nm:10s} | {info['acc']:.4f}% ({info['errs']:3d} err, skip={info['skipped']}) | fast={info['fast_pct']:5.1f}% avgB={info['avg_beam']:4.1f} "
                f"| total={info['t_total_ms']:5.2f}ms vram_peak={info['vram_peak_mb']:.1f}MB rss={info['rss_mb']:.1f}MB",
                flush=True,
            )

    Path(args.out).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
