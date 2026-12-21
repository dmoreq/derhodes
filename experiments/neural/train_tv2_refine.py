"""Exp C: Fine-tune TaggerV2 into TaggerV2-Refine (2-pass iterative masked-refinement tagger).

Adds a zero-initialized refine_proj: Linear(64, d, bias=False) (only 0.06 MB fp16!)
that reuses self.out(form_id) to inject revealed accented word forms back into the
Transformer hidden states on Pass 2.

Pass 1 (reveal_mask == 0) stays compatible with TaggerV2; Pass 2 (reveal_mask == 1 on
high-confidence locked words) sees full bidirectional accented context and re-predicts
only the remaining ambiguous words.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tagger_v2 import K_MAX, TaggerV2, build_tagger_tables, packed_sent_mask_and_pos

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True


class TaggerV2Refine(TaggerV2):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        d = self.key_emb.embedding_dim
        self.refine_proj = nn.Linear(64, d, bias=False)
        nn.init.zeros_(self.refine_proj.weight)

    def forward(
        self,
        keys: torch.Tensor,
        cases: torch.Tensor,
        pos: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        reveal_fids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = keys.shape
        if pos is None:
            pos = (
                torch.arange(T, device=keys.device)
                .clamp(0, self.max_len - 1)
                .unsqueeze(0)
                .expand(B, T)
            )
        if attn_mask is None:
            attn_mask = (keys != 0)[:, None, None, :].expand(B, 1, T, T)
            eye = torch.eye(T, dtype=torch.bool, device=keys.device).view(1, 1, T, T)
            attn_mask = attn_mask | eye
        x = self.key_emb(keys) + self.case_emb(cases)
        if reveal_fids is not None:
            # reveal_fids == n_forms means "not revealed" (masked out)
            mask = (reveal_fids < self.n_forms).unsqueeze(-1).to(x.dtype)
            x = x + self.refine_proj(self.out(reveal_fids)) * mask
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, pos, attn_mask)
        h = self.proj(self.norm(x))
        cid = self.cand[keys]
        w = self.out(cid)
        logits = (w @ h.unsqueeze(-1)).squeeze(-1) + self.bias(cid).squeeze(-1)
        return logits.masked_fill(~self.cmask[keys], -1e4)


def main() -> int:
    data_dir = sys.argv[1]
    minutes = float(sys.argv[2])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_path = f"{data_dir}/lm_vocab.json"
    tbl = build_tagger_tables(vocab_path, K_MAX)
    tid_to_key = tbl["tid_to_key"].to(dev)
    tid_to_slot = tbl["tid_to_slot"].to(dev)
    cand = tbl["cand"]
    n_forms = tbl["n_forms"]
    cand_dev = cand.to(dev)

    # Map (key, slot) -> form_id (or n_forms if invalid)
    def gold_fids(keys: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
        g_safe = gold.clamp(min=0)
        fids = cand_dev[keys, g_safe]
        return torch.where(
            gold >= 0,
            torch.where(fids >= 0, fids, torch.full_like(fids, n_forms)),
            torch.full_like(fids, n_forms),
        )

    init_ckpt = os.environ.get("INIT", "/content/models/tagger_v2_best.pt")
    cfg_p = init_ckpt + ".json"
    cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8")) if Path(cfg_p).exists() else {}
    d = int(cfg.get("d", 512))
    layers = int(cfg.get("layers", 8))
    heads = int(cfg.get("heads", 8))
    d_ff = int(cfg.get("d_ff", 1536))
    seq_len = int(cfg.get("max_len", 256))
    B = int(os.environ.get("B", "64"))
    grad_accum = int(os.environ.get("GRAD_ACCUM", "1"))
    LR = float(os.environ.get("LR", "2e-4"))
    warm = int(os.environ.get("WARM", "300"))
    out_best = os.environ.get("OUT_BEST", "/content/tv2_refine_best.pt")

    out_cfg = dict(cfg)
    out_cfg["refine"] = True
    Path(out_best + ".json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")

    tr_t = np.memmap(f"{data_dir}/train_toks.bin", dtype=np.uint16, mode="r")
    tr_c = np.memmap(f"{data_dir}/train_case.bin", dtype=np.uint8, mode="r")
    va_t = np.memmap(f"{data_dir}/val_toks.bin", dtype=np.uint16, mode="r")
    va_c = np.memmap(f"{data_dir}/val_case.bin", dtype=np.uint8, mode="r")
    n_tr, n_va = len(tr_t), len(va_t)

    m = TaggerV2Refine(
        n_keys=tbl["n_keys"],
        n_forms=n_forms,
        cand=cand,
        d=d,
        layers=layers,
        heads=heads,
        d_ff=d_ff,
        max_len=seq_len,
        dropout=0.05,
    ).to(dev)
    if os.path.exists(init_ckpt):
        sd = torch.load(init_ckpt, map_location=dev)
        sd_f = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        missing, unexpected = m.load_state_dict(sd_f, strict=False)
        print(f"Loaded {init_ckpt} | missing={missing} unexpected={unexpected}", flush=True)

    # Higher LR for new refine_proj so it adapts quickly while backbone stays stable
    proj_params = list(m.refine_proj.parameters())
    proj_ids = {id(p) for p in proj_params}
    base_params = [p for p in m.parameters() if id(p) not in proj_ids]
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": LR, "weight_decay": 0.02},
            {"params": proj_params, "lr": LR * 10.0, "weight_decay": 0.0},
        ]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    def sample_batch(rng, bs):
        starts = rng.integers(0, n_tr - seq_len, size=bs)
        tk = np.stack([tr_t[s : s + seq_len] for s in starts]).astype(np.int64)
        cs = np.stack([tr_c[s : s + seq_len] for s in starts]).astype(np.int64)
        return (
            torch.from_numpy(tk).pin_memory().to(dev, non_blocking=True),
            torch.from_numpy(cs).pin_memory().to(dev, non_blocking=True),
        )

    @torch.no_grad()
    def eval_val():
        m.eval()
        ok1 = tot1 = ok2 = tot2 = 0
        n_win = min(64, (n_va - seq_len) // seq_len)
        gen = torch.Generator(device=dev).manual_seed(123)
        for i in range(0, n_win, 16):
            j_end = min(i + 16, n_win)
            tk = torch.from_numpy(
                np.stack([va_t[j * seq_len : (j + 1) * seq_len] for j in range(i, j_end)]).astype(
                    np.int64
                )
            ).to(dev)
            cs = torch.from_numpy(
                np.stack([va_c[j * seq_len : (j + 1) * seq_len] for j in range(i, j_end)]).astype(
                    np.int64
                )
            ).to(dev)
            keys = tid_to_key[tk]
            gold = tid_to_slot[tk]
            mask = gold >= 0
            attn_mask, pos = packed_sent_mask_and_pos(tk, seq_len)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                l1 = m(keys, cs, pos=pos, attn_mask=attn_mask)
            p1 = l1.argmax(-1)
            ok1 += int((p1[mask] == gold[mask]).sum().item())
            tot1 += int(mask.sum().item())

            # Pass 2: reveal 80% of tokens where Pass 1 was right (simulates confident locked tokens)
            gf = gold_fids(keys, gold)
            rev_prob = torch.rand(keys.shape, device=dev, generator=gen)
            reveal = mask & (p1 == gold) & (rev_prob < 0.85)
            rev_fids = torch.where(reveal, gf, torch.full_like(gf, n_forms))
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                l2 = m(keys, cs, pos=pos, attn_mask=attn_mask, reveal_fids=rev_fids)
            p2 = l2.argmax(-1)
            unrev = mask & (~reveal)
            ok2 += int((p2[unrev] == gold[unrev]).sum().item())
            tot2 += int(unrev.sum().item())
        m.train()
        return ok1 / max(tot1, 1), ok2 / max(tot2, 1)

    def save_fp16(path: str):
        torch.save(
            {k: (v.half() if v.is_floating_point() else v) for k, v in m.state_dict().items()}, path
        )

    a1, a2 = eval_val()
    print(f"INIT val pass1_acc={a1:.4f} pass2_unrev_acc={a2:.4f}", flush=True)

    rng = np.random.default_rng(int(time.time()) & 0xFFFF)
    t0 = last = time.time()
    total_s = minutes * 60.0
    step = seen = 0
    best_score = -1.0
    ema = None

    while time.time() - t0 < total_s:
        frac = (time.time() - t0) / total_s
        mult = min(1.0, (step + 1) / warm) * (
            0.1 + 0.45 * (1.0 + math.cos(math.pi * min(frac, 1.0)))
        )
        opt.param_groups[0]["lr"] = LR * mult
        opt.param_groups[1]["lr"] = LR * 10.0 * mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            tk, cs = sample_batch(rng, B)
            keys = tid_to_key[tk]
            gold = tid_to_slot[tk]
            mask = gold >= 0
            attn_mask, pos = packed_sent_mask_and_pos(tk, seq_len)

            if step % 3 == 0:
                # Pass 1 step: preserve/improve pure unaccented tagging
                rev_fids = None
                target = gold
            else:
                # Pass 2 step: reveal random 50-95% of gold word forms, predict the rest
                gf = gold_fids(keys, gold)
                p_rev = 0.50 + 0.45 * torch.rand((B, 1), device=dev)
                reveal = mask & (torch.rand(keys.shape, device=dev) < p_rev)
                rev_fids = torch.where(reveal, gf, torch.full_like(gf, n_forms))
                target = torch.where(reveal, torch.full_like(gold, -1), gold)

            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = m(keys, cs, pos=pos, attn_mask=attn_mask, reveal_fids=rev_fids)
                loss = (
                    F.cross_entropy(
                        logits.float().reshape(-1, K_MAX), target.reshape(-1), ignore_index=-1
                    )
                    / grad_accum
                )
            scaler.scale(loss).backward()
            step_loss += float(loss.item())
            seen += B * seq_len

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        ema = step_loss if ema is None else 0.98 * ema + 0.02 * step_loss
        step += 1

        if time.time() - last >= 60.0 or step == 10:
            last = time.time()
            el = last - t0
            a1, a2 = eval_val()
            sc = 0.5 * a1 + 0.5 * a2
            tag = ""
            if sc > best_score:
                best_score = sc
                save_fp16(out_best)
                tag = " *BEST*"
            print(
                f"step {step:5d} {el / 60:5.1f}/{minutes:.0f}m ({frac:4.0%}) loss={ema:.4f} "
                f"pass1={a1:.4f} pass2_unrev={a2:.4f} tok/s={seen / el:,.0f}{tag}",
                flush=True,
            )

    a1, a2 = eval_val()
    if 0.5 * a1 + 0.5 * a2 > best_score:
        save_fp16(out_best)
    print(f"DONE steps={step} final pass1={a1:.4f} pass2_unrev={a2:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
