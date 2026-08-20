"""
Correctness tests.  ``python tests/test_ngfeat.py``  (or ``pytest tests/ -q``)

Every mechanical claim in the README is checked here, including the two bugs that were
found the hard way and would otherwise ship silently.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ngfeat import (GPT, GPTConfig, NgramFeaturizer, SparseFeatureEmbedding, TiedHead,
                    bytepos_features, identifier_pieces, ngrams_of, stable_hash)
from ngfeat.features import pack

TOKENS = [b"run", b" run", b"Run", b"runs", b"nation", b"creation", b"a", b"!",
          b"the", b"ing", b"supercalifragilistic", b"",
          "é".encode(), "日本語".encode(),
          "पुस्तक".encode(),          # पुस्तक
          b"\xe0\xa4\xaa\xe0\xa5",                                    # partial codepoint
          b"getUserName", b"MAX_SIZE"]


def _ng(B=512, **kw):
    return NgramFeaturizer(B=B, **kw).fit_transform(TOKENS,
                                                    [1.0] * len(TOKENS))


# ---------------------------------------------------------------- hashing
def test_stable_hash_is_process_independent():
    code = ("import sys;sys.path.insert(0,'.');from ngfeat import stable_hash;"
            "print(stable_hash('the'), stable_hash('the',1))")
    root = str(Path(__file__).resolve().parent.parent)
    a = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True).stdout
    b = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True).stdout
    assert a == b and a.strip(), "stable_hash must not vary across processes"
    print("  ok  stable_hash is process-independent (builtin hash() is NOT)")


def test_hash_seeds_differ():
    assert stable_hash("the", 0) != stable_hash("the", 1)
    print("  ok  different salts give different buckets (k>1 is meaningful)")


# ---------------------------------------------------------------- surface handling
def test_partial_codepoint_is_preserved():
    from ngfeat.ngram import token_bytes_to_chars
    raw = b"\xe0\xa4\xaa\xe0\xa5"                      # 'प' + half of 'ु'
    chars = token_bytes_to_chars(raw)
    assert chars.encode("utf-8", "surrogateescape") == raw, "must round-trip"
    assert "�" not in chars, "'replace' would destroy information here"
    print("  ok  partial UTF-8 codepoints survive losslessly (surrogateescape)")


def test_identifier_pieces_ascii():
    assert identifier_pieces("getUserName") == ["get", "user", "name"]
    assert identifier_pieces("MAX_SIZE") == ["max", "_", "size"]
    assert identifier_pieces("HTTPServer") == ["http", "server"]
    print("  ok  identifier splitting handles camelCase / SCREAMING_CASE")


def test_identifier_pieces_keeps_indic_whole():
    """Regression: a non-ASCII run must NOT be shredded per character."""
    w = "पुस्तक"          # पुस्तक
    assert identifier_pieces(w) == [w], identifier_pieces(w)
    a = ngrams_of(w, 3, 6, split_identifiers=True)
    b = ngrams_of(w, 3, 6, split_identifiers=False)
    assert a == b, "identifier splitting must be a no-op on pure non-ASCII text"
    print("  ok  identifier splitting leaves Indic scripts untouched")


def test_ngram_boundary_markers():
    g = ngrams_of("run", 3, 3, whole=False)
    assert "<ru" in g and "un>" in g and "run" in g
    print("  ok  n-grams carry < > boundary markers")


def test_ngrams_position_free():
    """The whole point: 'run' and ' run' must SHARE atoms, unlike byte-position."""
    a, b = ngrams_of("run", 3, 6), ngrams_of(" run", 3, 6)
    assert len(a & b) > 0, "n-grams must survive a leading space"
    bp_a = {(c, p) for p, c in enumerate(b"run")}
    bp_b = {(c, p) for p, c in enumerate(b" run")}
    assert len(bp_a & bp_b) == 0, "byte-position shares nothing (that is the problem)"
    print(f"  ok  'run'/' run' share {len(a&b)} n-grams but 0 byte-position atoms")


# ---------------------------------------------------------------- features
def test_no_beta_for_ngram_features():
    f = _ng()
    assert float(f.beta.abs().max()) == 0.0
    print("  ok  n-gram features need no z-norm rank-1 correction (beta == 0)")


def test_bytepos_has_beta():
    f = bytepos_features(TOKENS, pos_dim=16)
    assert float(f.beta.abs().max()) > 0.0
    print("  ok  byte-position features DO carry a beta offset (z-norm densifies)")


def test_sparse_dense_roundtrip():
    for f in (_ng(), bytepos_features(TOKENS, pos_dim=16)):
        recon = f.sparse_csr().to_dense()
        if float(f.beta.abs().max()) > 0:
            recon = recon - f.beta[:, None]
        assert (recon - f.dense()).abs().max() < 1e-4
    print("  ok  sparse and dense feature views agree")


def test_empty_token_handling():
    """
    The two featurisers differ here, deliberately.

    byte-position has nothing to encode for a zero-length token, so it yields the zero
    vector -- and ``alpha`` and ``beta`` must BOTH vanish, or the sparse path
    reintroduces a spurious all-ones offset for that row.

    n-grams still produce the boundary-only atom ``<>``, which is a perfectly good
    distinct feature.  That is better than a zero vector: a zero embedding is
    indistinguishable from "no information", whereas ``<>`` identifies the token.
    """
    i = TOKENS.index(b"")
    bp = bytepos_features(TOKENS, pos_dim=16)
    assert float(bp.alpha[i]) == 0.0 and float(bp.beta[i]) == 0.0
    assert bp.dense()[i].abs().max() < 1e-6

    f = _ng()
    assert int(f.mask[i].sum()) == 1, "empty token should still get the <> atom"
    assert torch.isfinite(f.dense()[i]).all()
    print("  ok  empty token: byte-position -> exact zero; n-gram -> distinct '<>' atom")


def test_ngram_uses_every_slot():
    """Capacity claim: unlike byte-position, hashing fills the whole feature space."""
    tb = [f"tok{i}".encode() for i in range(4000)]
    f = NgramFeaturizer(B=1024, n_hashes=2, dedicated_frac=0.5).fit_transform(tb)
    d = f.diagnostics()
    assert d["slot_utilisation"] > 0.95, d
    bp = bytepos_features(tb, pos_dim=16).diagnostics()
    assert bp["slot_utilisation"] < 0.25, bp
    print(f"  ok  n-gram slot use {d['slot_utilisation']:.0%} vs "
          f"byte-position {bp['slot_utilisation']:.0%}")


def test_two_hashes_remove_token_collisions():
    tb = [f"w{i}".encode() for i in range(3000)]
    fz1 = NgramFeaturizer(B=1024, n_hashes=1, dedicated_frac=0.0).fit(tb)
    fz2 = NgramFeaturizer(B=1024, n_hashes=2, dedicated_frac=0.0).fit(tb)
    c1 = fz1.collision_report(tb)["tokens_with_duplicate_signature"]
    c2 = fz2.collision_report(tb)["tokens_with_duplicate_signature"]
    assert c2 <= c1
    assert c2 == 0, c2
    print(f"  ok  k=1 leaves {c1} colliding tokens, k=2 leaves {c2}")


# ---------------------------------------------------------------- head
def test_embedding_matrix_shape_ties():
    f = _ng()
    emb = SparseFeatureEmbedding(f, 64)
    ref = torch.nn.Embedding(f.V, 64)
    assert emb.embedding_matrix().shape == ref.weight.shape
    print(f"  ok  E is {tuple(emb.embedding_matrix().shape)} == nn.Embedding.weight")


def test_forward_equals_matrix_lookup():
    emb = SparseFeatureEmbedding(_ng(), 64)
    ids = torch.tensor([[0, 3, 5], [7, 1, 2]])
    assert (emb(ids) - emb.embedding_matrix()[ids]).abs().max() < 1e-5
    print("  ok  forward(ids) == embedding_matrix()[ids]")


def test_both_logit_paths_agree():
    for name, f in (("ngram", _ng()), ("bytepos", bytepos_features(TOKENS, pos_dim=16))):
        head = TiedHead(SparseFeatureEmbedding(f, 96), residual_rank=4)
        torch.nn.init.normal_(head.res_V, std=0.02)
        torch.manual_seed(0)
        h = torch.randn(12, 96)
        a, b = head._logits_dense(h), head._logits_assoc(h)
        rel = (a - b).abs().max() / a.abs().max()
        assert rel < 1e-4, (name, rel)
    print("  ok  dense and reassociated logit paths agree (both featurisers)")


def test_beta_omission_biases_by_length():
    """The silent bug: dropping beta looks fine but biases by token byte length."""
    tb = [bytes([97] * n) for n in range(1, 15)] * 3
    f = bytepos_features(tb, pos_dim=16)
    head = TiedHead(SparseFeatureEmbedding(f, 64))
    torch.manual_seed(0)
    h = torch.randn(8, 64)
    correct = head._logits_dense(h)
    W = head._W
    naive = torch.sparse.mm(head._S.to(h.dtype), (h @ W).t()).t() * head.logit_scale
    err = (correct - naive)[0].detach().numpy()
    lens = np.array([len(t) for t in tb], dtype=float)
    r = float(np.corrcoef(err, lens)[0, 1])
    assert abs(r) > 0.9, r
    print(f"  ok  omitting beta biases logits by byte length (r = {r:.3f})")


def test_logit_calibration():
    head = TiedHead(SparseFeatureEmbedding(bytepos_features(TOKENS, pos_dim=16), 192))
    rms = head.output_matrix().pow(2).mean().sqrt().item()
    assert abs(rms - 0.02) / 0.02 < 0.05, rms
    print(f"  ok  output matrix calibrated to RMS {rms:.4f}")


def test_gradient_reaches_projection_from_output():
    emb = SparseFeatureEmbedding(_ng(), 64)
    head = TiedHead(emb)
    emb.projection.weight.grad = None
    head(torch.randn(4, 64)).sum().backward()
    assert emb.projection.weight.grad.norm().item() > 0
    print("  ok  gradient reaches W_proj through the output path")


# ---------------------------------------------------------------- model
def test_all_arms_forward_and_account():
    f = _ng()
    bp = bytepos_features(TOKENS, pos_dim=16)
    V = len(TOKENS)
    x = torch.randint(0, V, (2, 8))
    io = {}
    for arm, feats in [("bpe_tied", None), ("bpe_untied", None),
                       ("bytepos_untied", bp), ("bytepos_tied", bp),
                       ("ngram_tied", f), ("ngram_untied", f)]:
        m = GPT(GPTConfig(vocab_size=V, arm=arm, d_model=64, n_layer=2, n_head=2,
                          block_size=8), features=feats)
        logits, loss = m(x, x)
        assert logits.shape == (2, 8, V) and torch.isfinite(loss)
        io[arm] = m.param_breakdown()["output_side"]
    assert io["bpe_tied"] == 0
    assert io["ngram_tied"] < io["ngram_untied"]
    assert io["bytepos_tied"] < io["bytepos_untied"]
    print(f"  ok  all six arms forward; tied heads store no output matrix")


def test_fit_residual_matches_least_squares():
    """
    ``fit_residual`` is reported as ``sqrt(1 - rank/V)`` rather than by solving a least
    squares problem, because the two agree and the rank form is far cheaper.  This
    checks the agreement on a case where the constraint actually binds (rank < V).
    """
    tb = [f"token{i:04d}".encode() for i in range(600)]
    f = NgramFeaturizer(B=256, n_hashes=2, dedicated_frac=0.0).fit_transform(tb)
    d = f.diagnostics(sample_target_dim=8)
    assert d["rank"] < f.V, "need rank < V for the comparison to be meaningful"
    assert abs(d["fit_residual"] - d["fit_residual_measured"]) < 0.03, d
    print(f"  ok  rank-based residual {d['fit_residual']:.3f} matches measured "
          f"{d['fit_residual_measured']:.3f} (rank {d['rank']} < V {f.V})")


def test_featuriser_is_reproducible():
    a, b = _ng(), _ng()
    assert torch.equal(a.indices, b.indices) and torch.equal(a.mask, b.mask)
    print("  ok  featuriser rebuilt from scratch is bit-identical")


if __name__ == "__main__":
    torch.set_num_threads(2)
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print(f"running {len(fns)} tests\n")
    for fn in fns:
        fn()
    print(f"\nall {len(fns)} tests passed")
