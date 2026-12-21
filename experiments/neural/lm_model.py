"""AccentedLM: GPT-style causal LM with RMSNorm, RoPE, SwiGLU, Flash/SDPA attention,
and a joint next-token case head.

Joint factorization for a sentence (toks, cases):
  log P(tok_t | prefix) + w_case * log P(case_t | prefix, tok_t)

~44M parameters at default config (V=32768, d=512, layers=8, heads=8, d_ff=1536).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope(
    head_dim: int, max_len: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.shape[2]
    c = cos[:T].to(x.dtype)[None, None, :, :]
    s = sin[:T].to(x.dtype)[None, None, :, :]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.head_dim = d // heads
        self.dropout = dropout
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(d, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = CausalSelfAttention(d, heads, dropout)
        self.n2 = RMSNorm(d)
        self.ff = SwiGLU(d, d_ff, dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x), cos, sin)
        x = x + self.ff(self.n2(x))
        return x


class AccentedLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32768,
        d: int = 512,
        layers: int = 8,
        heads: int = 8,
        d_ff: int = 1536,
        max_len: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.case_emb = nn.Embedding(4, d)
        self.blocks = nn.ModuleList([Block(d, heads, d_ff, dropout) for _ in range(layers)])
        self.norm = RMSNorm(d)
        # Joint case head: predicts case(y_{t+1}) given (h_t, emb(y_{t+1}))
        self.case_proj = nn.Linear(d, 128, bias=False)
        self.tok_case_proj = nn.Linear(d, 128, bias=False)
        self.case_head = nn.Linear(128, 4)
        cos, sin = precompute_rope(d // heads, max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.padding_idx is not None:
                    nn.init.zeros_(mod.weight[mod.padding_idx])

    def hidden(self, toks: torch.Tensor, cases: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(toks) + self.case_emb(cases)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.norm(x)

    def forward(self, toks: torch.Tensor, cases: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits_tok [B, T-1, V], logits_case [B, T-1, 4]) predicting shifted targets."""
        h = self.hidden(toks[:, :-1], cases[:, :-1])
        logits_tok = F.linear(h, self.tok_emb.weight)
        tgt_tok_emb = self.tok_emb(toks[:, 1:])
        logits_case = self.case_head(F.silu(self.case_proj(h) + self.tok_case_proj(tgt_tok_emb)))
        return logits_tok, logits_case

    @torch.no_grad()
    def score_sequences(
        self,
        toks: torch.Tensor,
        cases: torch.Tensor,
        pad_id: int = 0,
        alpha_min_id: int = 24,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact joint log-prob per sequence: returns (ll_tok [B], ll_case [B]).

        ll_tok sums log P(tok_{t+1} | prefix) for all non-pad targets (incl. <eos> and punct).
        ll_case sums log P(case_{t+1} | prefix, tok_{t+1}) for word tokens (id >= alpha_min_id).
        """
        logits_tok, logits_case = self.forward(toks, cases)
        tgt_t = toks[:, 1:]
        tgt_c = cases[:, 1:]
        # Token log-probs
        nll_tok = F.cross_entropy(
            logits_tok.float().reshape(-1, self.vocab_size),
            tgt_t.reshape(-1),
            ignore_index=pad_id,
            reduction="none",
        ).view(tgt_t.shape)
        tok_mask = tgt_t != pad_id
        ll_tok = (-nll_tok * tok_mask).sum(dim=1)
        # Case log-probs on word tokens only
        nll_case = F.cross_entropy(
            logits_case.float().reshape(-1, 4),
            tgt_c.reshape(-1),
            reduction="none",
        ).view(tgt_c.shape)
        case_mask = (tgt_t >= alpha_min_id) & (tgt_c < 3)
        ll_case = (-nll_case * case_mask).sum(dim=1)
        return ll_tok, ll_case
