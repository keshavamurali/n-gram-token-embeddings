"""
Byte-position featuriser -- the original paper's codec, expressed as SparseFeatures.

Kept so every comparison in this repo is apples-to-apples: the same head, the same
model body, the same training loop, only the featuriser swapped.  Index convention,
length normalisation and z-normalisation all match the reference implementation at
https://github.com/theschoolofai/kronecker-embeddings.

    kappa(b) = (1/sqrt(L)) * sum_p  onehot_256(b_p) (x) onehot_dp(p)
    slot     = byte_value * pos_dim + position

Note the ``beta`` term this produces.  z-normalising a *sparse* vector makes it
dense -- the zeros become a small negative constant -- so the exact feature vector is

    z(kappa_v) = alpha_v * onehot_support(v)  -  beta_v * 1

and any "just gather the sparse indices" implementation that omits ``beta`` is wrong.
The failure is subtle enough to be dangerous: the missing term is *almost* a constant
shift, which softmax absorbs (KL ~ 0, top-1 agrees), but the residual correlates
r ~ 0.99 with token byte length -- a silent bias for or against tokens by how they
are spelled.  ``tests/`` guards this.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import Tensor

from .features import SparseFeatures

EPS = 1e-6


def utf8_safe_truncate(raw: bytes, max_len: int) -> bytes:
    """Truncate to <= max_len bytes without splitting a UTF-8 codepoint."""
    if len(raw) <= max_len:
        return raw
    cut = max_len
    while cut > 0:
        try:
            raw[:cut].decode("utf-8")
            return raw[:cut]
        except UnicodeDecodeError:
            cut -= 1
    return b""


def bytepos_features(
    token_bytes: Sequence[bytes],
    pos_dim: int = 16,
    char_dim: int = 256,
    length_normalize: bool = True,
    z_normalize: bool = True,
) -> SparseFeatures:
    """The paper's codec as :class:`SparseFeatures`."""
    V = len(token_bytes)
    B = char_dim * pos_dim
    A = pos_dim
    indices = torch.zeros(V, A, dtype=torch.long)
    mask = torch.zeros(V, A, dtype=torch.bool)
    lengths = torch.zeros(V, dtype=torch.float32)

    for i, raw in enumerate(token_bytes):
        trunc = utf8_safe_truncate(bytes(raw), pos_dim)
        L = len(trunc)
        lengths[i] = L
        for p in range(L):
            indices[i, p] = trunc[p] * pos_dim + p
            mask[i, p] = True

    nonempty = (lengths > 0).float()
    L = lengths.clamp(min=1.0)
    g = torch.rsqrt(L) if length_normalize else torch.ones_like(L)

    if not z_normalize:
        alpha, beta = g * nonempty, torch.zeros(V)
    else:
        mean = L * g / B
        var = (L * g * g / B - mean * mean).clamp(min=0.0)
        inv = 1.0 / (var.sqrt() + EPS)
        alpha = g * inv * nonempty
        beta = mean * inv * nonempty

    return SparseFeatures(
        indices, mask, alpha, beta, B,
        name=f"bytepos_dp{pos_dim}",
        meta={"pos_dim": pos_dim, "char_dim": char_dim,
              "z_normalize": z_normalize, "length_normalize": length_normalize,
              "truncated_tokens": int((torch.tensor([len(bytes(r)) for r in token_bytes])
                                      > pos_dim).sum())},
    )


def position_occupancy(token_bytes: Sequence[bytes], pos_dim: int = 16) -> Tensor:
    """
    How many vocabulary entries actually reach each byte position.

    This is where the paper's capacity goes missing: the tail positions are used by a
    handful of tokens, so the corresponding rows of ``W_proj`` receive almost no
    gradient, and only ~18% of the ``256 * pos_dim`` slots are ever occupied at all.
    """
    counts = torch.zeros(pos_dim, dtype=torch.long)
    for raw in token_bytes:
        L = len(utf8_safe_truncate(bytes(raw), pos_dim))
        counts[:L] += 1
    return counts
