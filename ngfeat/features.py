"""
SparseFeatures -- the common currency between a featuriser and the tied head.

The central design claim of this repo is that **the tied output head does not care
where the features come from**.  Byte-position atoms, character n-grams, anything --
as long as each token maps to a sparse set of feature slots, the head works, the
weight tying works, and the reassociation speedup works.

So everything downstream speaks exactly one language: this class.

A featuriser produces, for a vocabulary of V tokens over B feature slots:

    indices  (V, A) int64   padded slot ids per token
    mask     (V, A) bool    which entries of `indices` are real
    alpha    (V,)   float   per-token scale on the support
    beta     (V,)   float   per-token coefficient on an all-ones offset

so that token v's feature vector is

    f_v  =  alpha_v * onehot_support(v)  -  beta_v * 1                     (1)

The ``beta`` term exists only because the original paper z-normalises its codec,
which turns a sparse vector dense (the zeros become a small negative constant).
Carrying it explicitly is what lets the sparse/reassociated paths stay *exact*;
dropping it is the silent bug documented in ``docs`` and guarded in the tests.

For the n-gram featuriser ``beta`` is identically zero -- we normalise by
1/sqrt(#atoms) and never z-normalise, so the vector stays genuinely sparse and the
whole rank-1 correction disappears.  One of several ways the n-gram route is simpler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor


@dataclass
class SparseFeatures:
    """Sparse token -> feature-slot map.  See module docstring for the algebra."""

    indices: Tensor          # (V, A) int64
    mask: Tensor             # (V, A) bool
    alpha: Tensor            # (V,) float32
    beta: Tensor             # (V,) float32
    B: int                   # number of feature slots
    name: str = "features"
    meta: Optional[dict] = None

    # ---------------------------------------------------------------- basics
    @property
    def V(self) -> int:
        return self.indices.shape[0]

    @property
    def max_atoms(self) -> int:
        return self.indices.shape[1]

    @property
    def nnz(self) -> int:
        return int(self.mask.sum())

    @property
    def atoms_per_token(self) -> float:
        return self.nnz / max(1, self.V)

    def to(self, device) -> "SparseFeatures":
        return SparseFeatures(
            self.indices.to(device), self.mask.to(device), self.alpha.to(device),
            self.beta.to(device), self.B, self.name, self.meta,
        )

    # ---------------------------------------------------------------- views
    def sparse_csr(self, dtype=torch.float32) -> Tensor:
        """``(V, B)`` sparse CSR holding only the alpha-weighted support of eq. (1)."""
        rows = torch.arange(self.V, device=self.indices.device).unsqueeze(1).expand_as(self.indices)
        r, c = rows[self.mask], self.indices[self.mask]
        v = self.alpha.unsqueeze(1).expand_as(self.indices)[self.mask].to(dtype)
        S = torch.sparse_coo_tensor(torch.stack([r, c]), v, (self.V, self.B), dtype=dtype)
        return S.coalesce().to_sparse_csr()

    def dense(self, dtype=torch.float32) -> Tensor:
        """Full ``(V, B)`` dense feature table, including the -beta offset."""
        out = torch.zeros(self.V, self.B, dtype=dtype, device=self.indices.device)
        rows = torch.arange(self.V, device=self.indices.device).unsqueeze(1).expand_as(self.indices)
        out[rows[self.mask], self.indices[self.mask]] = (
            self.alpha.unsqueeze(1).expand_as(self.indices)[self.mask].to(dtype)
        )
        if float(self.beta.abs().max()) > 0:
            out = out - self.beta.unsqueeze(1)
        return out

    # ---------------------------------------------------------------- stats
    def diagnostics(self, sample_target_dim: int = 0, seed: int = 0) -> dict:
        """
        Slot utilisation and (optionally) an expressiveness estimate.

        ``used``  -- feature slots that any token actually occupies.  The paper's
                     byte-position codec wastes ~82% of its slots here.
        ``rank``  -- rank of the (V, B) feature matrix.  This is the real capacity
                     bound: it is the dimension of the space of *scoring functions
                     over the vocabulary* the scheme can realise.  A free embedding
                     table has rank V.
        ``fit_residual`` -- sqrt(1 - rank/V), the fraction of an arbitrary target
                     that is structurally unreachable.  Computed from rank rather
                     than by least squares (they agree to 3 decimals; see tests).
        """
        used = int(torch.unique(self.indices[self.mask]).numel())
        d = {"name": self.name, "B": self.B, "V": self.V, "used_slots": used,
             "slot_utilisation": used / self.B, "atoms_per_token": self.atoms_per_token,
             "nnz": self.nnz}
        dense = self.dense()
        # float64 is REQUIRED here.  torch.linalg.matrix_rank on a float32 matrix of this
        # size is materially inaccurate: on a constructed 8192x8192 0/1 matrix of known
        # rank 5176 it returns 5928.  Since rank is the central diagnostic in this repo,
        # computing it in single precision quietly inflates every capacity claim.
        rank = int(torch.linalg.matrix_rank(dense.double(), tol=1e-6))
        d["rank"] = rank
        d["fit_residual"] = float((1.0 - rank / self.V) ** 0.5)
        if sample_target_dim:
            g = torch.Generator().manual_seed(seed)
            T = torch.randn(self.V, sample_target_dim, generator=g)
            # pinv, not lstsq: torch's default lstsq driver assumes rows >= cols, and
            # our feature matrix is usually WIDE (B > V), which silently returns garbage.
            W = torch.linalg.pinv(dense.double()) @ T.double()
            d["fit_residual_measured"] = float(
                (dense.double() @ W - T.double()).norm() / T.double().norm())
        return d


def cosine(feats: SparseFeatures, i: int, j: int) -> float:
    """Cosine between two tokens' *support sets* (ignores alpha/beta scaling)."""
    a = set(feats.indices[i][feats.mask[i]].tolist())
    b = set(feats.indices[j][feats.mask[j]].tolist())
    if not a or not b:
        return 0.0
    return len(a & b) / (len(a) * len(b)) ** 0.5


def pack(index_sets, B: int, alpha_mode: str = "inv_sqrt", name: str = "features",
         meta: Optional[dict] = None) -> SparseFeatures:
    """
    Build a :class:`SparseFeatures` from a list of per-token slot-id sets.

    ``alpha_mode``:
      ``"inv_sqrt"`` -- alpha = 1/sqrt(#atoms).  Keeps the expected squared norm at
                        1 regardless of how many atoms a token has, so short and long
                        tokens hand the transformer a comparably-scaled vector.
      ``"one"``      -- alpha = 1.
    """
    V = len(index_sets)
    A = max((len(s) for s in index_sets), default=1)
    A = max(A, 1)
    indices = torch.zeros(V, A, dtype=torch.long)
    mask = torch.zeros(V, A, dtype=torch.bool)
    for i, s in enumerate(index_sets):
        ids = sorted(s)
        if ids:
            indices[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, : len(ids)] = True
    counts = mask.sum(1).clamp(min=1).float()
    alpha = torch.rsqrt(counts) if alpha_mode == "inv_sqrt" else torch.ones(V)
    alpha = alpha * (mask.sum(1) > 0).float()          # empty token -> all-zero vector
    return SparseFeatures(indices, mask, alpha, torch.zeros(V), B, name, meta or {})
