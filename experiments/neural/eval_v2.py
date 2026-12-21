"""Stage 1 decoder/evaluator: K=16 union pool, OOV emission penalty, punctuation-transparent
encoding/decoding, short-sentence emissions, temperature/lambda and ensemble sweep.

Usage:
  VD_DATA=.tmp/corpus_v4/data .venv/bin/python experiments/neural/eval_v2.py --mode sweep
  VD_DATA=.tmp/corpus_v4/data .venv/bin/python experiments/neural/eval_v2.py --mode eval \
      --sets ext-tune,dev,test,external,nrl --lam 1.0 --temp 1.0 --oov -15.0 --viterbi-mode B \
      --ckpts .tmp/neural/big_final.pt:512:8
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import torch

VN_ROOT = os.environ.get("VN_ROOT", str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VN_ROOT)

from model import L, Tagger, load_vocab

from vndiacritics.eval import read_registers, score
from vndiacritics.model import Model
from vndiacritics.normalize import nfc, strip_accent, strip_accent_keep_case
from vndiacritics.restore import _SENTENCE_END, Restorer

DATA_EVAL_DIR = os.path.join(VN_ROOT, "vndiacritics/data")
P_TOK = re.compile(r"([,.!?;:…\"'()\[\]])")
KEY_FN = lambda s: re.sub(r"[\W_]+", "", strip_accent(s).lower())


def load_eval_sets() -> dict[str, dict[str, list[str]]]:
    load = lambda n: read_registers(
        Path(f"{DATA_EVAL_DIR}/eval_{n}.txt").read_text(encoding="utf-8")
    )
    nrl = load("nrl")
    nk = {KEY_FN(s) for v in nrl.values() for s in v}
    ext = {k: [s for s in v if KEY_FN(s) not in nk] for k, v in load("external").items()}
    return {
        "ext-tune": ext,
        "nrl": nrl,
        "dev": load("dev"),
        "test": load("test"),
        "external": load("external"),
    }


def tokenize_punct(s: str) -> str:
    return " ".join(P_TOK.sub(r" \1 ", s).split())


def load_tagger(
    ckpt_spec: str, vocab_path: str, dev: torch.device
) -> tuple[Tagger, dict, list, dict]:
    parts = ckpt_spec.split(":")
    ck = parts[0]
    d = int(parts[1]) if len(parts) > 1 else 512
    layers = int(parts[2]) if len(parts) > 2 else 8
    V, forms, cand = load_vocab(vocab_path)
    kid = {k: i + 3 for i, k in enumerate(V["keys"])}
    net = Tagger(len(V["keys"]) + 3, len(forms), cand, d, layers, heads=d // 64).to(dev)
    sd = torch.load(ck, map_location=dev)
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    net.eval()
    return net, V, forms, kid


def encode_tokens(
    toks: list[str], kid: dict[str, int], skip_punct_only: bool = True
) -> tuple[list[int], list[int], list[int]]:
    split = Restorer._split_punct
    ks, cs, imap = [], [], []
    for i, t in enumerate(toks):
        core = nfc(split(t)[1])
        if not core or not any(ch.isalpha() for ch in core):
            if skip_punct_only and not core:
                continue
            ks.append(2)
            cs.append(3)
            imap.append(i)
            continue
        low = core.lower()
        cs.append(
            0
            if low == core
            else 2
            if core.isupper() and len(core) > 1
            else 1
            if core[0].isupper()
            else 3
        )
        ks.append(kid.get(strip_accent(low), 1))
        imap.append(i)
    return ks[:L], cs[:L], imap[:L]


@torch.no_grad()
def compute_emissions(
    net: Tagger,
    V: dict,
    kid: dict[str, int],
    srcs: list[str],
    dev: torch.device,
    temp: float = 1.0,
    skip_punct_only: bool = True,
    batch_size: int = 256,
) -> list[list[dict[str, float] | None]]:
    out: list[list[dict[str, float] | None]] = []
    for s in range(0, len(srcs), batch_size):
        chunk = srcs[s : s + batch_size]
        enc_ = [encode_tokens(x.split(), kid, skip_punct_only) for x in chunk]
        n = max(max(len(k), 1) for k, _, _ in enc_)
        kk = torch.zeros(len(enc_), n, dtype=torch.long)
        cc = torch.full((len(enc_), n), 3, dtype=torch.long)
        for i, (k, c, _) in enumerate(enc_):
            if k:
                kk[i, : len(k)] = torch.tensor(k)
                cc[i, : len(c)] = torch.tensor(c)
        logits = net(kk.to(dev), cc.to(dev))
        if temp != 1.0:
            logits = logits / temp
        lp = torch.log_softmax(logits, -1).cpu().numpy()
        for i, (k, _, imap) in enumerate(enc_):
            toks = chunk[i].split()
            row: list[dict[str, float] | None] = [None] * len(toks)
            for pos, (key, orig_i) in enumerate(zip(k, imap)):
                if key < 3:
                    continue
                kw = V["keys"][key - 3]
                row[orig_i] = {f: float(lp[i, pos, j]) for j, f in enumerate(V["rows"][kw])}
            out.append(row)
    return out


def average_emissions(
    ems_list: list[list[list[dict[str, float] | None]]],
) -> list[list[dict[str, float] | None]]:
    n_sent = len(ems_list[0])
    out = []
    for si in range(n_sent):
        n_tok = len(ems_list[0][si])
        row = []
        for ti in range(n_tok):
            dicts = [em[si][ti] for em in ems_list if em[si][ti] is not None]
            if not dicts:
                row.append(None)
                continue
            avg = {}
            for k in dicts[0]:
                avg[k] = sum(d.get(k, -15.0) for d in dicts) / len(dicts)
            # Re-normalize log probs
            mx = max(avg.values())
            lse = mx + math.log(sum(math.exp(v - mx) for v in avg.values()))
            row.append({k: v - lse for k, v in avg.items()})
        out.append(row)
    return out


def make_union_cols(
    r: Restorer,
    tokens: list[str],
    em: list[dict[str, float] | None],
    k_max: int = 16,
    cap: int = 20,
):
    cols: list[list[str]] = []
    affixes: list[tuple[str, str]] = []
    uni_get = r._uni.get
    for i, t in enumerate(tokens):
        lead, core, trail = r._split_punct(t)
        if core:
            low = core.lower()
            forms = r._idx.candidates(low)
            if not forms:
                forms = [low]
            else:
                ranked = sorted(forms, key=lambda w: -uni_get(w, 0))
                sel = ranked[:k_max]
                if i < len(em) and em[i] is not None:
                    seen = set(sel)
                    # Add any tagger candidate missing from top-k_max
                    for f in ranked[k_max:]:
                        if f in em[i] and f not in seen:
                            sel.append(f)
                            seen.add(f)
                    if len(sel) > cap:
                        sel = sorted(sel, key=lambda w: -uni_get(w, 0))[:cap]
                forms = sel
        else:
            forms = [""]
        cols.append(forms)
        affixes.append((lead, trail))
    return cols, affixes


def _case_bonuses_for_active(
    r: Restorer,
    tokens: list[str],
    cols: list[list[str]],
    active_idx: list[int],
) -> list[list[list[float]] | None]:
    """Case bonuses over active (non-punct) columns, checking _SENTENCE_END on original prev token."""
    out: list[list[list[float]] | None] = [None] * len(active_idx)
    if r._case is None:
        return out
    cores = [r._split_punct(t)[1] for t in tokens]
    for ai in range(2, len(active_idx)):
        oi = active_idx[ai]
        prev_oi = active_idx[ai - 1]
        c = cores[oi]
        if not c[:1].isupper() or (len(c) > 1 and c.isupper()):
            continue
        # Check sentence-end on immediately preceding original token OR any skipped punct between prev_oi and oi
        is_sent_end = False
        for between in range(prev_oi, oi):
            if tokens[between].endswith(_SENTENCE_END):
                is_sent_end = True
                break
        if is_sent_end:
            continue
        out[ai] = r._case_rows(cores[prev_oi], cols[prev_oi], cols[oi])
    return out


def decode_sentence(
    r: Restorer,
    text: str,
    em: list[dict[str, float] | None],
    lam: float = 1.0,
    oov_pen: float = -15.0,
    viterbi_mode: str = "B",
    k_max: int = 16,
    cap: int = 20,
    use_union: bool = True,
) -> str:
    if not text.strip():
        return text
    matches = list(re.finditer(r"\S+", text))
    tokens = [m.group() for m in matches]
    if use_union:
        cols, affixes = make_union_cols(r, tokens, em, k_max=k_max, cap=cap)
    else:
        r._max_candidates = k_max
        cols, affixes = r._columns(tokens)

    def em_score(oi: int, f: str) -> float:
        if oi < len(em) and em[oi] is not None:
            return lam * em[oi].get(f, oov_pen)
        return 0.0

    def run_v2(
        sub_cols: list[list[str]], orig_indices: list[int], bon: list[list[list[float]] | None]
    ) -> list[str]:
        m_len = len(sub_cols)
        if m_len == 0:
            return []
        if m_len == 1:
            oi = orig_indices[0]
            uni_denom = r._uni_denom
            best_f = max(
                sub_cols[0],
                key=lambda f: math.log((r._uni.get(f, 0) + 1) / uni_denom) + em_score(oi, f),
            )
            return [best_f]
        E = [[em_score(orig_indices[ai], f) for f in col] for ai, col in enumerate(sub_cols)]
        first = [r._transition_row(sub_cols[0], c, True) for c in sub_cols[1]]
        if m_len == 2:
            best_sc = float("-inf")
            best_kj = (0, 0)
            for j in range(len(sub_cols[1])):
                for k in range(len(sub_cols[0])):
                    sc = first[j][k] + E[0][k] + E[1][j]
                    if sc > best_sc:
                        best_sc = sc
                        best_kj = (k, j)
            return [sub_cols[0][best_kj[0]], sub_cols[1][best_kj[1]]]
        bon_use = [None] * m_len
        for ai in range(2, m_len):
            b = bon[ai]
            if b is not None:
                bon_use[ai] = [
                    [b[mm][j] + E[ai][mm] for j in range(len(sub_cols[ai - 1]))]
                    for mm in range(len(sub_cols[ai]))
                ]
            else:
                bon_use[ai] = [
                    [E[ai][mm]] * len(sub_cols[ai - 1]) for mm in range(len(sub_cols[ai]))
                ]
        states = {
            (k, j): (first[j][k] + E[0][k] + E[1][j], -1)
            for j in range(len(sub_cols[1]))
            for k in range(len(sub_cols[0]))
        }
        hist = [states]
        for ai in range(2, m_len):
            states = r._extend(states, sub_cols, ai, bon_use[ai])
            hist.append(states)
        k, j = max(states, key=lambda kj: states[kj][0])
        idx = [0] * m_len
        idx[-2], idx[-1] = k, j
        for ai in range(m_len - 1, 1, -1):
            idx[ai - 2] = hist[ai - 1][(idx[ai - 1], idx[ai])][1]
        return [col[x] for col, x in zip(sub_cols, idx)]

    if viterbi_mode == "B":
        active_idx = [i for i, c in enumerate(cols) if c != [""]]
        sub_cols = [cols[i] for i in active_idx]
        bon = _case_bonuses_for_active(r, tokens, cols, active_idx)
        sub_chosen = run_v2(sub_cols, active_idx, bon)
        chosen = [""] * len(cols)
        for oi, w in zip(active_idx, sub_chosen):
            chosen[oi] = w
    else:
        all_idx = list(range(len(cols)))
        bon = r._case_bonuses(tokens, cols) if len(cols) > 2 else [None] * len(cols)
        chosen = run_v2(cols, all_idx, bon)

    out: list[str] = []
    end = 0
    for m, word, (lead, trail) in zip(matches, chosen, affixes):
        out.append(text[end : m.start()])
        out.append(r._reapply_case(m.group(), lead + word + trail))
        end = m.end()
    out.append(text[end:])
    return "".join(out)


def grade_set(
    r: Restorer, regs: dict[str, list[str]], srcs: list[str], em: list, **kw
) -> tuple[Any, list[str]]:
    gold = [g for v in regs.values() for g in v]
    pred = [decode_sentence(r, s, e, **kw) for s, e in zip(srcs, em)]
    sc = score(gold, pred)
    per = []
    off = 0
    for reg, v in regs.items():
        s2 = score(v, pred[off : off + len(v)])
        per.append(f"{reg[:16]} {s2.accuracy:.2%} ({s2.total - s2.correct})")
        off += len(v)
    return sc, per


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("sweep", "eval"), default="eval")
    ap.add_argument("--sets", default="ext-tune,dev,test,external,nrl")
    ap.add_argument("--ckpts", default=".tmp/neural/big_final.pt:512:8")
    ap.add_argument("--vocab", default=".tmp/neural/vocab.json")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--oov", type=float, default=-15.0)
    ap.add_argument("--viterbi-mode", choices=("A", "B"), default="B")
    ap.add_argument("--k-max", type=int, default=16)
    ap.add_argument("--cap", type=int, default=20)
    ap.add_argument("--no-union", action="store_true")
    ap.add_argument("--no-skip-punct", action="store_true")
    args = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = Model.load(os.environ.get("VD_DATA"))
    r = m._restorer
    sets_all = load_eval_sets()
    ckpt_specs = [s for s in args.ckpts.split(",") if s]

    if args.mode == "sweep":
        ext_regs = sets_all["ext-tune"]
        G_orig = [g for v in ext_regs.values() for g in v]
        S_orig = [strip_accent_keep_case(g) for g in G_orig]
        G_ptok = [tokenize_punct(g) for g in G_orig]
        S_ptok = [strip_accent_keep_case(g) for g in G_ptok]
        ext_ptok_regs = {}
        off = 0
        for reg, v in ext_regs.items():
            ext_ptok_regs[reg] = G_ptok[off : off + len(v)]
            off += len(v)

        print("=== Loading primary tagger ===", flush=True)
        net, V, _, kid = load_tagger(ckpt_specs[0], args.vocab, dev)

        print(
            "\n=== 1. Mode A vs B & union pool on detokenized + punct-tokenized ext-tune ===",
            flush=True,
        )
        em_orig_skip = compute_emissions(net, V, kid, S_orig, dev, temp=1.0, skip_punct_only=True)
        em_orig_noskip = compute_emissions(
            net, V, kid, S_orig, dev, temp=1.0, skip_punct_only=False
        )
        em_ptok_skip = compute_emissions(net, V, kid, S_ptok, dev, temp=1.0, skip_punct_only=True)
        em_ptok_noskip = compute_emissions(
            net, V, kid, S_ptok, dev, temp=1.0, skip_punct_only=False
        )

        for label, em_o, em_p, vmode, use_u in [
            ("baseline(noskip,A,nounion,K10,oov0)", em_orig_noskip, em_ptok_noskip, "A", False),
            ("skip+A+nounion+K16+oov-15", em_orig_skip, em_ptok_skip, "A", False),
            ("skip+A+union+K16+oov-15", em_orig_skip, em_ptok_skip, "A", True),
            ("skip+B+nounion+K16+oov-15", em_orig_skip, em_ptok_skip, "B", False),
            ("skip+B+union+K16+oov-15", em_orig_skip, em_ptok_skip, "B", True),
        ]:
            k_m = 10 if "K10" in label else 16
            oov_p = 0.0 if "oov0" in label else -15.0
            so, _ = grade_set(
                r,
                ext_regs,
                S_orig,
                em_o,
                lam=1.0,
                oov_pen=oov_p,
                viterbi_mode=vmode,
                k_max=k_m,
                cap=20,
                use_union=use_u,
            )
            sp, _ = grade_set(
                r,
                ext_ptok_regs,
                S_ptok,
                em_p,
                lam=1.0,
                oov_pen=oov_p,
                viterbi_mode=vmode,
                k_max=k_m,
                cap=20,
                use_union=use_u,
            )
            print(
                f"  {label:36s} | detok: {so.accuracy:.4%} ({so.total - so.correct}, skip={so.skipped}) | ptok: {sp.accuracy:.4%} ({sp.total - sp.correct}, skip={sp.skipped})",
                flush=True,
            )

        print(
            "\n=== 2. Temperature & lambda sweep on ext-tune (mode B, union, skip_punct, K16, oov=-15) ===",
            flush=True,
        )
        for temp in (0.8, 1.0, 1.2, 1.5):
            em_t = (
                em_orig_skip
                if temp == 1.0
                else compute_emissions(net, V, kid, S_orig, dev, temp=temp, skip_punct_only=True)
            )
            row = []
            for lam in (0.8, 1.0, 1.2, 1.5):
                so, _ = grade_set(
                    r,
                    ext_regs,
                    S_orig,
                    em_t,
                    lam=lam,
                    oov_pen=-15.0,
                    viterbi_mode="B",
                    k_max=16,
                    cap=20,
                    use_union=True,
                )
                row.append(f"lam={lam}:{so.accuracy:.4%}({so.total - so.correct})")
            print(f"  T={temp}: " + "  ".join(row), flush=True)

        print(
            "\n=== 3. Ensemble check on ext-tune (log-prob avg, T=1.0, lam=1.0, mode B, union) ===",
            flush=True,
        )
        candidates = [
            (
                "big_final+big_e_35",
                [".tmp/neural/big_final.pt:512:8", ".tmp/neural/big_e_35.pt:512:8"],
            ),
            (
                "big_final+big_c_130",
                [".tmp/neural/big_final.pt:512:8", ".tmp/neural/big_c_130.pt:512:8"],
            ),
            (
                "big_final+big_e_35+big_c_130",
                [
                    ".tmp/neural/big_final.pt:512:8",
                    ".tmp/neural/big_e_35.pt:512:8",
                    ".tmp/neural/big_c_130.pt:512:8",
                ],
            ),
            (
                "big_final+ckpt_r3(d384l6)",
                [".tmp/neural/big_final.pt:512:8", ".tmp/neural/ckpt_r3.pt:384:6"],
            ),
        ]
        cache: dict[str, list] = {".tmp/neural/big_final.pt:512:8": em_orig_skip}
        for name, specs in candidates:
            ems = []
            for sp in specs:
                if sp not in cache:
                    n2, V2, _, k2 = load_tagger(sp, args.vocab, dev)
                    cache[sp] = compute_emissions(
                        n2, V2, k2, S_orig, dev, temp=1.0, skip_punct_only=True
                    )
                    del n2
                ems.append(cache[sp])
            avg_em = average_emissions(ems)
            so, _ = grade_set(
                r,
                ext_regs,
                S_orig,
                avg_em,
                lam=1.0,
                oov_pen=-15.0,
                viterbi_mode="B",
                k_max=16,
                cap=20,
                use_union=True,
            )
            print(f"  {name:30s}: {so.accuracy:.4%} ({so.total - so.correct})", flush=True)
        return 0

    # Eval mode
    nets = [load_tagger(sp, args.vocab, dev) for sp in ckpt_specs]
    for name in args.sets.split(","):
        regs = sets_all[name]
        G = [g for v in regs.values() for g in v]
        S = [strip_accent_keep_case(g) for g in G]
        ems = [
            compute_emissions(
                n, V, kid, S, dev, temp=args.temp, skip_punct_only=not args.no_skip_punct
            )
            for n, V, _, kid in nets
        ]
        em = ems[0] if len(ems) == 1 else average_emissions(ems)
        sc, per = grade_set(
            r,
            regs,
            S,
            em,
            lam=args.lam,
            oov_pen=args.oov,
            viterbi_mode=args.viterbi_mode,
            k_max=args.k_max,
            cap=args.cap,
            use_union=not args.no_union,
        )
        print(
            f"{name:10s} | {sc.accuracy:.4%} ({sc.correct}/{sc.total}, errs={sc.total - sc.correct}, skip={sc.skipped}) | [{'; '.join(per)}]",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
