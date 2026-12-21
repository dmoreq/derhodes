"""TaggerV2: Punctuation-aware bidirectional Transformer tagger (RoPE + SwiGLU + RMSNorm)
with packed-sentence block-diagonal attention isolation.

Built deterministically from lm_vocab.json (zero extra data prep).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("VN_ROOT", str(Path(__file__).resolve().parents[2])))

from lm_model import RMSNorm, SwiGLU, precompute_rope

BOS_ID = 1
PAD_ID = 0
K_MAX = 16


def _strip_acc(s: str) -> str:
    """Import strip_accent if available (local), else use bundled minimal fallback (Colab)."""
    try:
        from vndiacritics.normalize import strip_accent

        return strip_accent(s)
    except ImportError:
        import unicodedata

        out = []
        for ch in unicodedata.normalize("NFD", s):
            if unicodedata.combining(ch):
                continue
            if ch == "đ":
                out.append("d")
            elif ch == "Đ":
                out.append("D")
            else:
                out.append(ch)
        return unicodedata.normalize("NFC", "".join(out))


def build_tagger_tables(vocab_path: str | Path, k_max: int = K_MAX) -> dict:
    """Build deterministic key/candidate lookup tables from lm_vocab.json.

    IDs 0..23 (specials + punct) keep key_id == tid and slot == -1 (visible in attention,
    ignored in CE loss). Word IDs >= 24 are grouped by stripped form in frequency order.
    """
    data = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    itos: list[str] = data["tokens"]
    v_size = len(itos)
    alpha_min_id = len(data["specials"]) + len(data["puncts"])  # 24

    key_to_kid: dict[str, int] = {}
    keys_list: list[str] = list(itos[:alpha_min_id])  # indices 0..23 reserved
    rows: dict[int, list[str]] = {}
    tid_to_key = np.zeros(v_size, dtype=np.int64)
    tid_to_slot = np.full(v_size, -1, dtype=np.int64)

    for tid in range(alpha_min_id):
        tid_to_key[tid] = tid

    forms: list[str] = []
    form_to_fid: dict[str, int] = {}

    for tid in range(alpha_min_id, v_size):
        word = itos[tid]
        sk = _strip_acc(word)
        kid = key_to_kid.get(sk)
        if kid is None:
            kid = len(keys_list)
            key_to_kid[sk] = kid
            keys_list.append(sk)
            rows[kid] = []
        row = rows[kid]
        tid_to_key[tid] = kid
        if len(row) < k_max:
            slot = len(row)
            row.append(word)
            tid_to_slot[tid] = slot
            if word not in form_to_fid:
                form_to_fid[word] = len(forms)
                forms.append(word)

    n_keys = len(keys_list)
    n_forms = len(forms)
    cand = np.full((n_keys, k_max), -1, dtype=np.int64)
    for kid, row in rows.items():
        for slot, word in enumerate(row):
            cand[kid, slot] = form_to_fid[word]

    return {
        "itos": itos,
        "keys": keys_list,
        "key_to_kid": key_to_kid,
        "rows": rows,
        "forms": forms,
        "n_keys": n_keys,
        "n_forms": n_forms,
        "alpha_min_id": alpha_min_id,
        "tid_to_key": torch.from_numpy(tid_to_key),
        "tid_to_slot": torch.from_numpy(tid_to_slot),
        "cand": torch.from_numpy(cand),
    }


def apply_rope_pos(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE with explicit per-token positions. x: (B, H, T, D), pos: (B, T)."""
    c = cos[pos].to(x.dtype).unsqueeze(1)  # (B, 1, T, D/2)
    s = sin[pos].to(x.dtype).unsqueeze(1)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def packed_sent_mask_and_pos(
    toks: torch.Tensor, max_len: int, bos_id: int = BOS_ID, pad_id: int = PAD_ID
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute block-diagonal sentence attention mask and per-sentence local positions."""
    B, T = toks.shape
    sent_id = (toks == bos_id).cumsum(dim=1)  # (B, T)
    attn_mask = (sent_id[:, :, None] == sent_id[:, None, :]) & (toks[:, None, :] != pad_id)
    # Always allow a token to attend to itself to avoid all-False rows on padding
    eye = torch.eye(T, dtype=torch.bool, device=toks.device).unsqueeze(0)
    attn_mask = (attn_mask | eye).unsqueeze(1)  # (B, 1, T, T)

    # Local position resets to 0 at every <bos>
    idx = torch.arange(T, device=toks.device).unsqueeze(0).expand(B, T)
    bos_pos = torch.where(toks == bos_id, idx, torch.zeros_like(idx))
    last_bos = torch.cummax(bos_pos, dim=1).values
    pos = (idx - last_bos).clamp(0, max_len - 1)
    return attn_mask, pos


class BidirSelfAttention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.head_dim = d // heads
        self.dropout = dropout
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope_pos(q, cos, sin, pos)
        k = apply_rope_pos(k, cos, sin, pos)
        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=False
        )
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, D))


class BidirBlock(nn.Module):
    def __init__(self, d: int, heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = BidirSelfAttention(d, heads, dropout)
        self.n2 = RMSNorm(d)
        self.ff = SwiGLU(d, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.attn(self.n1(x), cos, sin, pos, attn_mask)
        x = x + self.ff(self.n2(x))
        return x


class TaggerV2(nn.Module):
    def __init__(
        self,
        n_keys: int,
        n_forms: int,
        cand: torch.Tensor,
        d: int = 512,
        layers: int = 8,
        heads: int = 8,
        d_ff: int = 1536,
        max_len: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_keys = n_keys
        self.n_forms = n_forms
        self.max_len = max_len
        self.key_emb = nn.Embedding(n_keys, d, padding_idx=0)
        self.case_emb = nn.Embedding(4, d)
        self.blocks = nn.ModuleList([BidirBlock(d, heads, d_ff, dropout) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.proj = nn.Linear(d, 64)
        self.out = nn.Embedding(n_forms + 1, 64)
        self.bias = nn.Embedding(n_forms + 1, 1)
        for mod in (self.key_emb, self.case_emb, self.out):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.key_emb.weight[0])
        nn.init.zeros_(self.bias.weight)
        c = cand.clone()
        c[c < 0] = n_forms
        self.register_buffer("cand", c, persistent=False)
        self.register_buffer("cmask", cand >= 0, persistent=False)
        cos, sin = precompute_rope(d // heads, max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        keys: torch.Tensor,
        cases: torch.Tensor,
        pos: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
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
            attn_mask = (keys != PAD_ID)[:, None, None, :].expand(B, 1, T, T)
            eye = torch.eye(T, dtype=torch.bool, device=keys.device).view(1, 1, T, T)
            attn_mask = attn_mask | eye
        x = self.key_emb(keys) + self.case_emb(cases)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, pos, attn_mask)
        h = self.proj(self.norm(x))
        cid = self.cand[keys]
        w = self.out(cid)
        logits = (w @ h.unsqueeze(-1)).squeeze(-1) + self.bias(cid).squeeze(-1)
        return logits.masked_fill(~self.cmask[keys], -1e4)
