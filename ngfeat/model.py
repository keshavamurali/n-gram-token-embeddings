"""
Small GPT with a swappable input/output pathway.

Arms (identical bodies, data, batch order and schedule; only the pathway differs):

    bpe_tied        nn.Embedding                     tied to it            (baseline)
    bpe_untied      nn.Embedding                     separate nn.Linear
    bytepos_untied  byte-position codec              separate nn.Linear    <- the paper
    bytepos_tied    byte-position codec              generated from it
    ngram_tied      hashed character n-grams         generated from it     <- this work
    ngram_untied    hashed character n-grams         separate nn.Linear
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .features import SparseFeatures
from .head import SparseFeatureEmbedding, TiedHead

ARMS = ("bpe_tied", "bpe_untied", "bytepos_untied", "bytepos_tied",
        "ngram_tied", "ngram_untied")
FEATURE_ARMS = ("bytepos_untied", "bytepos_tied", "ngram_tied", "ngram_untied")
TIED_HEAD_ARMS = ("bytepos_tied", "ngram_tied")


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 192
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 192
    dropout: float = 0.0
    bias: bool = False
    arm: str = "bpe_tied"
    tied_head_bias: bool = True
    residual_rank: int = 0
    semi_tied: bool = False
    tag: str = ""          # free-form label, e.g. "B4096"


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head, self.d_model, self.dropout = cfg.n_head, cfg.d_model, cfg.dropout
        self.attn = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        q, k, v = self.attn(x).split(C, dim=2)
        sh = lambda t: t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            sh(q), sh(k), sh(v), dropout_p=self.dropout if self.training else 0.0,
            is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, bias=cfg.bias)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=cfg.bias), nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model, bias=cfg.bias), nn.Dropout(cfg.dropout))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig, features: Optional[SparseFeatures] = None):
        super().__init__()
        if cfg.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}; got {cfg.arm!r}")
        if cfg.arm in FEATURE_ARMS and features is None:
            raise ValueError(f"arm {cfg.arm!r} needs a SparseFeatures")
        self.cfg = cfg
        self.uses_features = cfg.arm in FEATURE_ARMS
        self.tied = cfg.arm in TIED_HEAD_ARMS

        if self.uses_features:
            self.tok_emb = SparseFeatureEmbedding(features, cfg.d_model)
        else:
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model, bias=cfg.bias)

        self.tied_head: Optional[TiedHead] = None
        self.lm_head: Optional[nn.Linear] = None
        if self.tied:
            out_proj = None
            if cfg.semi_tied:
                out_proj = nn.Linear(self.tok_emb.B, cfg.d_model, bias=False)
                nn.init.normal_(out_proj.weight, std=1.0 / math.sqrt(self.tok_emb.B))
            self.tied_head = TiedHead(self.tok_emb, projection=out_proj,
                                      use_bias=cfg.tied_head_bias,
                                      residual_rank=cfg.residual_rank, mode="dense")
        elif cfg.arm == "bpe_tied":
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.tok_emb.weight
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)

    # ---------------- accounting ----------------
    def param_breakdown(self) -> dict:
        n = lambda ps: sum(p.numel() for p in ps)
        body = (n(self.blocks.parameters()) + n(self.ln_f.parameters())
                + n(self.pos_emb.parameters()))
        inp = (n(self.tok_emb.projection.parameters()) if self.uses_features
               else self.tok_emb.weight.numel())
        if self.cfg.arm == "bpe_tied":
            out = 0
        elif self.tied:
            out = self.tied_head.own_parameter_count()
        else:
            out = self.lm_head.weight.numel()
        return {"body": body, "input_side": inp, "output_side": out,
                "io_total": inp + out,
                "total_trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "B": self.tok_emb.B if self.uses_features else None,
                "atoms_per_token": (self.tok_emb.features.atoms_per_token
                                    if self.uses_features else None)}

    # ---------------- forward ----------------
    def forward(self, idx: Tensor, targets: Optional[Tensor] = None):
        T = idx.shape[1]
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.tied_head(x) if self.tied_head is not None else self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def estimate_loss(self, get_batch, n_batches: int = 20) -> float:
        self.eval()
        tot = 0.0
        for _ in range(n_batches):
            x, y = get_batch()
            tot += self(x, y)[1].item()
        self.train()
        return tot / n_batches

    @torch.no_grad()
    def domain_losses(self, ids, domain_spans, block_size, batch_size=8, n=6) -> dict:
        """Validation loss restricted to each domain's slice of the corpus."""
        import numpy as np
        self.eval()
        out = {}
        for dom, (lo, hi) in domain_spans.items():
            if hi - lo < block_size + 2:
                continue
            rng = np.random.default_rng(0)
            tot = 0.0
            for _ in range(n):
                ix = rng.integers(lo, hi - block_size - 1, size=batch_size)
                x = torch.from_numpy(np.stack([ids[i:i+block_size] for i in ix]).astype("int64"))
                y = torch.from_numpy(np.stack([ids[i+1:i+1+block_size] for i in ix]).astype("int64"))
                tot += self(x, y)[1].item()
            out[dom] = tot / n
        self.train()
        return out
