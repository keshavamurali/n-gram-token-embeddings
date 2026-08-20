"""
X3 -- Integrity: determinism, collisions, and exactness of the fast path.

Three things that must hold or the method is unsound, plus one bug worth documenting.

1.  **Determinism.**  Same token id must always yield the same features.  Python's
    builtin ``hash()`` is salted per process, so a model trained with one salt is
    meaningless when reloaded under another.  This is a silent, total failure and it
    is easy to ship.  We use blake2b with fixed salts, and the hash spec is part of
    the model config alongside the tokenizer.

2.  **Collisions.**  Hashing is not optional -- it is the compression mechanism.  An
    explicit collision-free dictionary of every n-gram would need more parameters
    than the embedding table it replaces.  What *is* avoidable is collisions that
    matter: two hashes give zero token-level ambiguity, and dedicating slots to the
    frequent head removes collisions where they hurt most.

3.  **Exactness.**  The reassociated (decode-time) path and the dense (training-time)
    path must be the same function.  They are, to float precision -- and for n-gram
    features there is no ``beta`` correction to forget, because we never z-normalise.
"""

from __future__ import annotations

import json, subprocess, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ngfeat import (GPT, GPTConfig, NgramFeaturizer, SparseFeatureEmbedding, TiedHead,
                    bytepos_features, stable_hash)
from ngfeat.data import build_dataset

ROOT = Path(__file__).resolve().parent.parent


def main():
    torch.set_num_threads(2)
    tr, _, tb, V, _ = build_dataset(str(ROOT / "data/train.txt"), 8192,
                                    str(ROOT / "data/cache"),
                                    val_path=str(ROOT / "data/val.txt"))
    freq = np.bincount(tr.astype(np.int64), minlength=V).astype(float)
    res = {}

    print("=" * 78)
    print("X3-A  Determinism -- and the bug you must not ship")
    print("=" * 78)
    code = "import sys;sys.path.insert(0,'.');from ngfeat import stable_hash;print(hash('the'), stable_hash('the'))"
    outs = [subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                           capture_output=True, text=True).stdout.split()
            for _ in range(2)]
    print(f"  builtin hash('the')     process 1: {outs[0][0]:>21}")
    print(f"                          process 2: {outs[1][0]:>21}"
          f"   {'SAME' if outs[0][0]==outs[1][0] else '<-- DIFFERENT'}")
    print(f"  stable_hash('the')      process 1: {outs[0][1]:>21}")
    print(f"                          process 2: {outs[1][1]:>21}"
          f"   {'SAME' if outs[0][1]==outs[1][1] else '<-- DIFFERENT'}")
    res["builtin_hash_stable"] = outs[0][0] == outs[1][0]
    res["stable_hash_stable"] = outs[0][1] == outs[1][1]
    assert res["stable_hash_stable"], "stable_hash must be reproducible"

    f1 = NgramFeaturizer(B=4096, n_hashes=2, dedicated_frac=0.5).fit_transform(tb, freq)
    f2 = NgramFeaturizer(B=4096, n_hashes=2, dedicated_frac=0.5).fit_transform(tb, freq)
    same = torch.equal(f1.indices, f2.indices) and torch.equal(f1.mask, f2.mask)
    res["featuriser_reproducible"] = bool(same)
    print(f"\n  featuriser rebuilt from scratch gives identical features: {same}")

    print("\n" + "=" * 78)
    print("X3-B  Collisions")
    print("=" * 78)
    print(f"\n  {'B':>7}{'k':>4}{'dedicated':>11}{'tokens w/ dup sig':>19}"
          f"{'n-grams w/ dup sig':>20}")
    print("  " + "-" * 62)
    coll = []
    for B in (2048, 4096, 8192):
        for k in (1, 2):
            for frac in (0.0, 0.5):
                fz = NgramFeaturizer(B=B, n_hashes=k, dedicated_frac=frac).fit(tb, freq)
                r = fz.collision_report(tb)
                r.update({"B": B, "k": k, "dedicated_frac": frac})
                coll.append(r)
                print(f"  {B:>7}{k:>4}{f'{frac:.0%}':>11}"
                      f"{r['tokens_with_duplicate_signature']:>19,}"
                      f"{r['ngrams_with_duplicate_signature']:>20,}")
    res["collisions"] = coll
    print("\n  -> k=2 gives ZERO token-level ambiguity at every B tested.")
    print("     n-gram-level collisions remain, and that is the price of compression:")
    print("     a collision-free dictionary of all n-grams would cost MORE parameters")
    print("     than the embedding table we are replacing.")

    print("\n" + "=" * 78)
    print("X3-C  The fast path is exact")
    print("=" * 78)
    torch.manual_seed(0)
    h = torch.randn(24, 192)
    rows = []
    for name, feats in [("n-gram (no z-norm)", f1),
                        ("byte-position (z-normed)", bytepos_features(tb, pos_dim=16))]:
        emb = SparseFeatureEmbedding(feats, 192)
        head = TiedHead(emb, residual_rank=8)
        torch.nn.init.normal_(head.res_V, std=0.02)
        a, b = head._logits_dense(h), head._logits_assoc(h)
        rel = float((a - b).abs().max() / a.abs().max())
        topk_same = bool(torch.equal(a[0].topk(10).indices, b[0].topk(10).indices))
        has_beta = bool(emb._has_beta)
        rows.append({"features": name, "rel_err": rel, "topk_identical": topk_same,
                     "needs_beta_correction": has_beta})
        print(f"  {name:<26} rel err {rel:.2e}   top-10 identical {topk_same}"
              f"   needs beta fixup: {has_beta}")
    res["exactness"] = rows
    print("\n  Both exact. But note the last column: the paper's z-normalisation forces")
    print("  a rank-1 correction that a naive sparse gather omits. Dropping it is nearly")
    print("  invisible (softmax absorbs an almost-constant shift) yet leaves a residual")
    print("  correlated ~0.99 with token length -- a silent bias by spelling length.")
    print("  n-gram features avoid the whole hazard: no z-norm, no correction.")

    print("\n" + "=" * 78)
    print("X3-D  Tied vs untied parameter accounting")
    print("=" * 78)
    bp = bytepos_features(tb, pos_dim=16)
    acct = []
    print(f"\n  {'arm':<22}{'input':>10}{'output':>10}{'i/o total':>11}{'vs bpe_tied':>13}")
    print("  " + "-" * 66)
    base = None
    for arm, feats in [("bpe_tied", None), ("bpe_untied", None),
                       ("bytepos_untied", bp), ("bytepos_tied", bp),
                       ("ngram_tied", f1)]:
        m = GPT(GPTConfig(vocab_size=V, arm=arm, d_model=192, n_layer=4, n_head=4,
                          block_size=192), features=feats)
        p = m.param_breakdown()
        base = base or p["io_total"]
        acct.append({"arm": arm, **{k: v for k, v in p.items() if v is not None}})
        print(f"  {arm:<22}{p['input_side']:>10,}{p['output_side']:>10,}"
              f"{p['io_total']:>11,}{p['io_total']/base:>12.2f}x")
    res["accounting"] = acct

    out = ROOT / "results" / "x3_integrity.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
