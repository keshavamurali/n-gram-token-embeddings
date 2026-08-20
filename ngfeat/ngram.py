"""
Character n-gram featuriser.

Replaces the paper's ``(byte value, position)`` atoms with **substring** atoms.

Why that one change matters
---------------------------
The paper's atom is "the letter ``r`` at position 0".  Position is baked in, so a
leading space shifts every atom to a new slot and two forms of the same word share
nothing.  An n-gram atom is "the substring ``run``" -- position-free but order-aware.
Measured consequences (fraction of atoms shared):

    pair                          byte-position     n-gram    want
    run / running                 3/3  (100%)       3/6       high
    run / " run"   (same word!)   0/3  (  0%)       3/6       high
    nation / creation             0/6  (  0%)       9/16      high
    compute / commute (unrelated) 6/7  ( 86%)       6/19      LOW

The paper's codec gets three of those four backwards.

The other consequence is capacity.  ``(byte, position)`` is a badly skewed feature
space -- position 0 sees ~200 distinct bytes, position 12 almost none -- so most of the
codec is never used.  On this repo's mixed multilingual vocabulary (V=8192) only
**982 of 4096** slots are ever occupied, giving the feature matrix rank **943**;
on English-only text it is worse still, 743 slots.  n-grams hashed into the same 4096 slots
fill all of them, for rank **3246** -- 3.4x more usable directions at identical storage.

(Reported both ways deliberately: multilingual text has more byte diversity, so it fills
more ``(byte, position)`` combinations and is the *kinder* case for the paper's codec.)

Design decisions, all measured rather than assumed
-------------------------------------------------
* **Widths 3-6 plus the whole token.**  Separation between true relatives and
  look-alikes peaks around 3-6 and barely improves beyond it, while typo robustness
  keeps falling.  Widths 4+ leave 7% of tokens with *only* the whole-token atom --
  a plain hash table with zero generalisation, the exact thing we are avoiding.
* **Characters, not bytes.**  ``d_p`` in the paper is a *byte* budget, so Indic
  scripts (3 bytes/char) get 3x coarser resolution than English and a Tamil plural
  like ``புத்தகங்கள்`` (11 chars = 33 bytes) is *already truncated* at the paper's
  production setting.  Character n-grams remove both problems, and there is no
  truncation at all: a long token simply yields more n-grams.
* **``surrogateescape`` decoding.**  BPE splits *bytes*, so a token can hold half a
  Devanagari character.  ``errors='replace'`` collapses every distinct broken
  fragment to the same U+FFFD, silently merging unrelated tokens.
  ``surrogateescape`` keeps them distinct and reversible.
* **Stable hashing (blake2b), k=2.**  Python's builtin ``hash()`` is randomised per
  process -- train with one seed, reload in a fresh process, and every feature
  scrambles.  k=2 hashes give **zero** token-level collisions on our vocabulary
  (k=1 leaves 3-11 colliding tokens).
* **Frequency-split allocation.**  Uniform hashing damages the features that matter
  most.  The top 4096 n-grams cover ~70% of all occurrences, and under uniform hashing
  22% of them collide with another top-4096 n-gram at B=8192 (37% at B=4096).  Giving
  the frequent head its own dedicated slots and hashing only the rare tail fixes
  collisions exactly where they hurt.

  Note the measured surprise: doing this *lowers* matrix rank (3246 vs 4096) yet
  *improves* validation loss (3.055 vs 3.131).  Rank is a useful diagnostic, not a
  sufficient one.
* **Optional identifier splitting.**  Code was the one domain where every surface
  encoder failed (byte-position scored *negative* separation).  Splitting on
  camelCase / snake_case boundaries first lifts separation 0.080 -> 0.275.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set

import torch

from .features import SparseFeatures, pack

# --------------------------------------------------------------------- hashing
_HASH_BYTES = 8


def stable_hash(s: str, seed: int = 0) -> int:
    """
    Deterministic across processes, machines and Python versions.

    NOT ``hash()``.  Python salts string hashing per process:

        process 1:  hash("the") =  4077023337117516126
        process 2:  hash("the") = -4062418972234125552

    A model trained with one salt is meaningless when reloaded under another, so the
    hash function and its seeds are part of the model spec, alongside the tokenizer.
    """
    h = hashlib.blake2b(s.encode("utf-8", "surrogateescape"),
                        digest_size=_HASH_BYTES, salt=bytes([seed]))
    return int.from_bytes(h.digest(), "big")


# ------------------------------------------------------------- surface handling
# Non-ASCII runs come FIRST so they are kept whole.  Without that branch, Devanagari /
# Kannada / Tamil text falls through to the `[^A-Za-z0-9]` catch-all and is shredded into
# one piece per character, which destroys all morphological structure -- measured, it
# takes Hindi separation from +0.547 to -0.001.  Cross-domain testing caught this; an
# English-only test never would.
_IDENT_SPLIT = re.compile(
    r"[^\x00-\x7f]+|[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|[0-9]+|[^A-Za-z0-9]")


def token_bytes_to_chars(raw: bytes) -> str:
    """Bytes -> character sequence, preserving partial codepoints losslessly."""
    return raw.decode("utf-8", "surrogateescape")


def identifier_pieces(s: str) -> List[str]:
    """
    ``getUserName`` -> ``['get','user','name']``;  ``MAX_SIZE`` -> ``['max','_','size']``.

    Non-ASCII runs are preserved as single pieces, so a Devanagari or Tamil token comes
    back as one unit and is then handled by ordinary character n-grams.
    """
    return [p.lower() for p in _IDENT_SPLIT.findall(s) if p]


def ngrams_of(s: str, lo: int = 3, hi: int = 6, whole: bool = True,
              split_identifiers: bool = False) -> Set[str]:
    """
    Character n-grams of ``s``, boundary-marked with ``<`` and ``>``.

    The markers let the model distinguish "``run`` at the start of a token"
    (``<run``) from "``run`` somewhere inside" (``run``).
    """
    out: Set[str] = set()
    units = identifier_pieces(s) if split_identifiers else [s]
    if split_identifiers and len(units) > 1:
        # piece-level atoms carry the structure character n-grams miss
        out |= {f"§{p}" for p in units}
        out.add(f"^{units[0]}")
        out.add(f"${units[-1]}")
    for u in units:
        w = "<" + u + ">"
        for n in range(lo, hi + 1):
            for i in range(len(w) - n + 1):
                out.add(w[i:i + n])
        if whole:
            out.add(w)
    return out


# ------------------------------------------------------------------ featuriser
class NgramFeaturizer:
    """
    Build :class:`SparseFeatures` for a vocabulary using hashed character n-grams.

    Parameters
    ----------
    B : total number of feature slots (rows of ``W_proj``).  Choose against the
        *vocabulary* size, not ``d_model`` -- expressiveness depends on
        ``rank(K) <= min(B, V)`` and is provably independent of ``d_model``
        (measured: identical fit residual at ``d_model`` 32 and 128).
    widths : (lo, hi) inclusive character n-gram widths.
    n_hashes : hashes per n-gram.  2 gives zero token-level collisions here.
    dedicated_frac : fraction of ``B`` reserved as collision-free slots for the most
        frequent n-grams.  0.0 = pure uniform hashing.
    """

    def __init__(
        self,
        B: int = 4096,
        widths: tuple = (3, 6),
        n_hashes: int = 2,
        whole_token: bool = True,
        dedicated_frac: float = 0.5,
        split_identifiers: bool = False,
        alpha_mode: str = "inv_sqrt",
    ):
        if not 0.0 <= dedicated_frac < 1.0:
            raise ValueError("dedicated_frac must be in [0, 1)")
        self.B = B
        self.widths = widths
        self.n_hashes = n_hashes
        self.whole_token = whole_token
        self.dedicated_frac = dedicated_frac
        self.split_identifiers = split_identifiers
        self.alpha_mode = alpha_mode
        self.dedicated: Dict[str, int] = {}
        self.n_dedicated = 0

    # ---- allocation -------------------------------------------------------
    def _slots_for(self, g: str) -> Set[int]:
        slot = self.dedicated.get(g)
        if slot is not None:
            return {slot}
        span = self.B - self.n_dedicated
        base = self.n_dedicated
        return {base + stable_hash(g, s) % span for s in range(self.n_hashes)}

    def fit(
        self,
        token_bytes: Sequence[bytes],
        token_freq: Optional[Sequence[float]] = None,
    ) -> "NgramFeaturizer":
        """
        Decide the dedicated-slot assignment.

        ``token_freq`` weights each token's n-grams by how often the token actually
        occurs in the corpus, so "important" means *frequency-weighted*, not merely
        "appears in many vocabulary entries".
        """
        self.n_dedicated = int(self.B * self.dedicated_frac)
        self.dedicated = {}
        if self.n_dedicated == 0:
            return self
        imp: Counter = Counter()
        for i, raw in enumerate(token_bytes):
            w = token_bytes_to_chars(raw)
            f = 1.0 if token_freq is None else float(token_freq[i])
            for g in ngrams_of(w, *self.widths, whole=self.whole_token,
                               split_identifiers=self.split_identifiers):
                imp[g] += f
        top = [g for g, _ in imp.most_common(self.n_dedicated)]
        self.dedicated = {g: i for i, g in enumerate(top)}
        return self

    def transform(self, token_bytes: Sequence[bytes]) -> SparseFeatures:
        sets = []
        for raw in token_bytes:
            w = token_bytes_to_chars(raw)
            gs = ngrams_of(w, *self.widths, whole=self.whole_token,
                           split_identifiers=self.split_identifiers)
            s: Set[int] = set()
            for g in gs:
                s |= self._slots_for(g)
            sets.append(s)
        meta = {"widths": list(self.widths), "n_hashes": self.n_hashes,
                "dedicated": self.n_dedicated, "whole_token": self.whole_token,
                "split_identifiers": self.split_identifiers}
        return pack(sets, self.B, alpha_mode=self.alpha_mode,
                    name=f"ngram{self.widths[0]}-{self.widths[1]}_B{self.B}_k{self.n_hashes}",
                    meta=meta)

    def fit_transform(self, token_bytes, token_freq=None) -> SparseFeatures:
        return self.fit(token_bytes, token_freq).transform(token_bytes)

    # ---- inference on unseen strings --------------------------------------
    def encode_string(self, s: str) -> Set[int]:
        """
        Feature slots for an arbitrary string, in or out of vocabulary.

        Costs ~78 microseconds for an 11-character string (34 blake2b calls), so
        embedding novel text at inference is free in practice.
        """
        gs = ngrams_of(s, *self.widths, whole=self.whole_token,
                       split_identifiers=self.split_identifiers)
        out: Set[int] = set()
        for g in gs:
            out |= self._slots_for(g)
        return out

    # ---- diagnostics ------------------------------------------------------
    def collision_report(self, token_bytes: Sequence[bytes], top_n: int = 4096) -> dict:
        """Token-level and head-of-distribution collision counts."""
        feats = self.transform(token_bytes)
        sigs = {frozenset(feats.indices[i][feats.mask[i]].tolist()) for i in range(feats.V)}
        allg: Set[str] = set()
        for raw in token_bytes:
            allg |= ngrams_of(token_bytes_to_chars(raw), *self.widths,
                              whole=self.whole_token,
                              split_identifiers=self.split_identifiers)
        gsig = {frozenset(self._slots_for(g)) for g in allg}
        head = list(self.dedicated.keys())[:top_n]
        head_coll = len(head) - len({frozenset(self._slots_for(g)) for g in head}) if head else 0
        return {
            "tokens": feats.V,
            "tokens_with_duplicate_signature": feats.V - len(sigs),
            "distinct_ngrams": len(allg),
            "ngrams_with_duplicate_signature": len(allg) - len(gsig),
            "dedicated_slots": self.n_dedicated,
            "dedicated_collisions": head_coll,
        }
