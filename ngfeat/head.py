"""
Sparse-feature embedding + tied output head, generic over the featuriser.

Two claims implemented here.

1.  **Weight tying is applicable.**  Section 3.5 of arXiv:2605.29459 says it is not,
    because ``D != d_model``.  That compares the wrong pair of matrices: standard
    tying (Press & Wolf 2017) ties the *embedding matrix*, and under any sparse-feature
    scheme that matrix still exists --

        E = F @ W_proj        (V, B) @ (B, d_model)  ->  (V, d_model)

    exactly the shape of ``nn.Embedding.weight``.  Tying is a composition, not a
    shape match.  Because the paper believed otherwise, its trained arm carries a
    standalone ``lm_head`` and ends up with *more* input+output parameters than the
    tied-BPE baseline it is measured against (the paper concedes "+3.1M" in its 6.9).

2.  **Sparsity makes the tied head cheap.**  Since ``f_v`` is sparse,

        <h, f_v W>  =  f_v . (W h)

    so compute ``u = W h`` once for the whole vocabulary, then each logit is a handful
    of gathered adds.  ``O(B*d_model + V*A)`` instead of ``O(V*d_model)`` per token.
    This is the mixed-product property that gives Kronecker factorisations their
    name; the original paper defines its embedding as a Kronecker product and then
    never uses it.

At V=131072, d_model=4096, B=8192 the analytic saving is 14.5x MACs and 13.2x weight
bytes, and a measured batch-1 decode goes 75.4 ms -> 9.2 ms (8.2x) -- with the output
matrix simply not existing.  Wall-clock on a 2-core box is load-dependent, so treat the
analytic ratio as the stable figure.  Bigger ``B`` buys expressiveness and sells speedup;
that trade is what the sweep in ``experiments/`` measures.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .features import SparseFeatures


class SparseFeatureEmbedding(nn.Module):
    """
    Drop-in ``nn.Embedding`` replacement: ``token id -> sparse features -> projection``.

    The only trainable parameter is the ``(B, d_model)`` projection.  The feature map
    itself is fixed and holds no gradient.
    """

    def __init__(self, features: SparseFeatures, d_model: int,
                 init: Literal["normal", "xavier"] = "normal"):
        super().__init__()
        self.features = features
        self.vocab_size = features.V
        self.d_model = d_model
        self.B = features.B

        self.projection = nn.Linear(self.B, d_model, bias=False)
        if init == "normal":
            nn.init.normal_(self.projection.weight, std=1.0 / math.sqrt(self.B))
        else:
            nn.init.xavier_uniform_(self.projection.weight)

        self.register_buffer("_beta", features.beta.clone(), persistent=False)
        self._S = features.sparse_csr()
        self._has_beta = float(features.beta.abs().max()) > 0

    # -------- nn.Embedding-compatible surface --------
    @property
    def num_embeddings(self) -> int:
        return self.vocab_size

    @property
    def embedding_dim(self) -> int:
        return self.d_model

    @property
    def weight(self) -> Tensor:
        return self.embedding_matrix()

    def embedding_matrix(self) -> Tensor:
        """
        Materialise ``E = F @ W_proj``, shape ``(V, d_model)``.

        Built through the *sparse* feature matrix, so it costs ``nnz * d_model``
        rather than ``V * B * d_model``.  At the experiment's scale that is ~54 MMAC
        instead of ~6.4 GMAC -- and it is why rebuilding ``E`` every training step is
        only ~0.005% overhead at production shapes (it amortises over the whole batch).
        """
        W = self.projection.weight                       # (d_model, B)
        E = torch.sparse.mm(self._S.to(W.dtype), W.t())   # (V, d_model)
        if self._has_beta:
            E = E - self._beta.unsqueeze(1) * W.sum(dim=1).unsqueeze(0)
        return E

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.embedding_matrix()[input_ids]

    def extra_repr(self) -> str:
        f = self.features
        return (f"V={self.vocab_size}, d_model={self.d_model}, B={self.B}, "
                f"features={f.name!r}, atoms/token={f.atoms_per_token:.1f}")


class TiedHead(nn.Module):
    """
    Output head generated from the same features (and optionally the same projection).

    Parameters
    ----------
    embedding : the input-side :class:`SparseFeatureEmbedding`.
    projection : ``None`` -> **fully tied**, reuse the input projection (zero extra
        parameters).  An ``nn.Linear`` -> **semi-tied**, a second ``B -> d_model``
        block over the *same* features, decoupling the two geometries.
    use_bias : per-token learned bias, ``|V|`` parameters.  Near-mandatory: a purely
        surface-derived output matrix cannot express unigram frequency ("the" is
        common, "zygote" is not) except through spelling.  Measured worth 0.063 nats.
    residual_rank : low-rank per-token residual ``E += U V``.  Restores per-token
        idiosyncrasy, which is the one thing an additive feature map structurally
        cannot provide -- logits otherwise obey ``logit(ab)+logit(cd) =
        logit(ad)+logit(cb)`` exactly and forever.  At rank 16 this cost 8.5% of a
        full output matrix and recovered 84.6% of the tying gap on byte-position
        features.

    Notes
    -----
    ``logit_scale`` is not optional.  A standard ``nn.Embedding`` initialises at
    std 0.02; a z-normalised codec produces rows ~700x larger, so the tied head starts
    at cross-entropy ~139 instead of ln(V) ~ 9 and never recovers.  Harmless on the
    input side (LayerNorm rescales) which is why the paper never hit it.  One scalar,
    calibrated at construction.
    """

    def __init__(
        self,
        embedding: SparseFeatureEmbedding,
        projection: Optional[nn.Linear] = None,
        use_bias: bool = True,
        residual_rank: int = 0,
        mode: Literal["dense", "assoc"] = "dense",
        calibrate_scale: bool = True,
        target_row_rms: float = 0.02,
    ):
        super().__init__()
        self.embedding = embedding
        self.vocab_size = embedding.vocab_size
        self.d_model = embedding.d_model
        self.B = embedding.B
        self.mode = mode
        self.semi_tied = projection is not None
        self.out_projection = projection

        self.bias = nn.Parameter(torch.zeros(self.vocab_size)) if use_bias else None
        self.residual_rank = residual_rank
        if residual_rank > 0:
            self.res_U = nn.Parameter(torch.randn(self.vocab_size, residual_rank) * 0.02)
            self.res_V = nn.Parameter(torch.zeros(residual_rank, self.d_model))
        else:
            self.res_U = self.res_V = None

        self._S = embedding._S
        self.register_buffer("_beta", embedding.features.beta.clone(), persistent=False)
        self._has_beta = embedding._has_beta

        self.logit_scale = nn.Parameter(torch.ones(()))
        if calibrate_scale:
            with torch.no_grad():
                rms = self._raw_matrix().pow(2).mean().sqrt().item()
                self.logit_scale.fill_(target_row_rms / max(rms, 1e-12))

    # -------- weights --------
    @property
    def _W(self) -> Tensor:
        if self.out_projection is not None:
            return self.out_projection.weight
        return self.embedding.projection.weight

    def _raw_matrix(self) -> Tensor:
        W = self._W
        E = torch.sparse.mm(self._S.to(W.dtype), W.t())
        if self._has_beta:
            E = E - self._beta.unsqueeze(1) * W.sum(dim=1).unsqueeze(0)
        return E

    def output_matrix(self) -> Tensor:
        """``(V, d_model)``, generated on demand -- never a stored parameter."""
        E = self._raw_matrix() * self.logit_scale
        if self.res_U is not None:
            E = E + self.res_U @ self.res_V
        return E

    # -------- the two equivalent paths --------
    def _logits_dense(self, h: Tensor) -> Tensor:
        """Build E, then one matmul. Best when many tokens share the cost of building E."""
        return h @ self.output_matrix().t()

    def _logits_assoc(self, h: Tensor) -> Tensor:
        """
        Reassociated: ``u = W h`` once, then gathered adds per token.

        Best at decode time, where there is no batch to amortise building ``E`` over.
        """
        W = self._W
        u = h @ W                                            # (N, B)
        logits = torch.sparse.mm(self._S.to(u.dtype), u.t()).t()
        if self._has_beta:
            logits = logits - self._beta.unsqueeze(0) * (h @ W.sum(dim=1)).unsqueeze(1)
        logits = logits * self.logit_scale
        if self.res_U is not None:
            logits = logits + (h @ self.res_V.t()) @ self.res_U.t()
        return logits

    def forward(self, h: Tensor) -> Tensor:
        shape = h.shape[:-1]
        flat = h.reshape(-1, self.d_model)
        logits = self._logits_dense(flat) if self.mode == "dense" else self._logits_assoc(flat)
        if self.bias is not None:
            logits = logits + self.bias
        return logits.view(*shape, self.vocab_size)

    def own_parameter_count(self) -> int:
        """Parameters the head adds beyond the shared projection."""
        n = self.logit_scale.numel()
        if self.bias is not None:
            n += self.bias.numel()
        if self.out_projection is not None:
            n += self.out_projection.weight.numel()
        if self.res_U is not None:
            n += self.res_U.numel() + self.res_V.numel()
        return n

    def extra_repr(self) -> str:
        kind = "semi-tied" if self.semi_tied else "fully-tied"
        return (f"{kind}, V={self.vocab_size}, B={self.B}, mode={self.mode!r}, "
                f"bias={self.bias is not None}, residual_rank={self.residual_rank}")


def head_cost(V: int, d_model: int, B: int, atoms_per_token: float,
              bytes_per_param: int = 2) -> dict:
    """Analytic per-token cost of a standard head vs a tied one."""
    std = V * d_model
    tied = B * d_model + V * atoms_per_token
    std_bytes = std * bytes_per_param
    tied_bytes = B * d_model * bytes_per_param + V * atoms_per_token * 4
    return {
        "standard_macs": std, "tied_macs": tied, "macs_ratio": std / tied,
        "standard_weight_bytes": std_bytes, "tied_weight_bytes": tied_bytes,
        "bytes_ratio": std_bytes / tied_bytes,
        "standard_params": std, "tied_params": 0,
    }
