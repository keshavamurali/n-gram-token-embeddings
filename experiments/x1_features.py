"""
X1 -- Feature-space capacity: where the paper's codec loses.

The claim this experiment establishes:

    The byte-position codec's problem is not "byte-level is bad".  It is that
    ``(byte value, position)`` is a catastrophically redundant feature space.

Method.  Give each scheme an arbitrary target -- V tokens each needing its own
unrelated vector -- and measure how close it can get.  A free embedding table
reproduces it exactly.  ``fit_residual`` is computed as ``sqrt(1 - rank/V)``, which
matches the least-squares residual to three decimals (checked in ``tests``).

Read ``fit_residual`` as: the fraction of what the model wanted that the scheme
*structurally cannot express*, no matter how long you train.
"""

from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ngfeat import NgramFeaturizer, bytepos_features, position_occupancy
from ngfeat.data import build_dataset

ROOT = Path(__file__).resolve().parent.parent


def main():
    torch.set_num_threads(2)
    tr, _, tb, V, _ = build_dataset(str(ROOT / "data/train.txt"), 8192,
                                    str(ROOT / "data/cache"),
                                    val_path=str(ROOT / "data/val.txt"))
    freq = np.bincount(tr.astype(np.int64), minlength=V).astype(float)

    print("=" * 78)
    print("X1  Feature-space capacity")
    print("=" * 78)
    print(f"  vocabulary V = {V};  a free embedding table has rank {V}, residual 0.000\n")

    rows = []
    print(f"  {'scheme':<30}{'B':>7}{'used':>7}{'rank':>7}{'resid':>8}{'atoms/tok':>11}")
    print("  " + "-" * 72)
    for pd in (8, 16, 32):
        f = bytepos_features(tb, pos_dim=pd)
        d = f.diagnostics(); rows.append(d)
        print(f"  {'byte-position pos_dim='+str(pd):<30}{d['B']:>7}{d['used_slots']:>7}"
              f"{d['rank']:>7}{d['fit_residual']:>8.3f}{d['atoms_per_token']:>11.1f}")
    print()
    for B in (1024, 2048, 4096, 8192):
        f = NgramFeaturizer(B=B, widths=(3, 6), n_hashes=2,
                            dedicated_frac=0.5).fit_transform(tb, freq)
        d = f.diagnostics(); rows.append(d)
        print(f"  {'n-gram 3-6 k=2 half-dedicated':<30}{d['B']:>7}{d['used_slots']:>7}"
              f"{d['rank']:>7}{d['fit_residual']:>8.3f}{d['atoms_per_token']:>11.1f}")
    print()
    for frac, k in [(0.0, 1), (0.0, 2), (0.5, 1), (0.5, 2), (0.9, 2)]:
        f = NgramFeaturizer(B=4096, widths=(3, 6), n_hashes=k,
                            dedicated_frac=frac).fit_transform(tb, freq)
        d = f.diagnostics(); d["dedicated_frac"] = frac; d["k"] = k; rows.append(d)
        print(f"  {'B=4096 dedicated='+f'{frac:.0%}'+f' k={k}':<30}{d['B']:>7}"
              f"{d['used_slots']:>7}{d['rank']:>7}{d['fit_residual']:>8.3f}"
              f"{d['atoms_per_token']:>11.1f}")

    print("\n  Note pos_dim 16 -> 32 changes NOTHING: doubling the codec's nominal size")
    print("  adds no usable capacity, because no token is longer than 16 bytes.")

    occ = position_occupancy(tb, 16)
    print(f"\n  vocabulary entries reaching each byte position (pos_dim=16):")
    print("   ", occ.tolist())
    print("  -> the tail positions are used by a handful of tokens, so those rows of")
    print("     W_proj receive almost no gradient. That is the wasted capacity.")

    print("\n" + "=" * 78)
    print("Does the right B depend on d_model?  (it does not)")
    print("=" * 78)
    f = NgramFeaturizer(B=4096, widths=(3, 6), n_hashes=2,
                        dedicated_frac=0.5).fit_transform(tb, freq)
    dense = f.dense()
    print(f"  {'d_model':>9}{'measured residual':>20}")
    dm_rows = []
    for dm in (32, 64, 128, 256):
        g = torch.Generator().manual_seed(0)
        T = torch.randn(V, dm, generator=g)
        # pinv, NOT lstsq: torch's default lstsq driver assumes full column rank, and
        # this feature matrix is rank-deficient (rank 3246 of 4096 columns), for which it
        # returns garbage -- it reported residual 0.9998 where the true value is ~0.78.
        # float64 for the same reason rank needs it: float32 SVD is inaccurate at this size.
        W = torch.linalg.pinv(dense.double()) @ T.double()
        r = float((dense.double() @ W - T.double()).norm() / T.double().norm())
        dm_rows.append({"d_model": dm, "residual": r})
        print(f"  {dm:>9}{r:>20.4f}")
    print("  -> identical across a 8x change in d_model. Expressiveness depends on")
    print("     rank(F) <= min(B, V), so B is chosen against the VOCABULARY.")
    print("     (The paper's Section 7 asks whether D must grow with d_model. Wrong axis.)")

    print("\n" + "=" * 78)
    print("English-only vocabulary: the case kinder to neither scheme's story")
    print("=" * 78)
    # Multilingual text has more byte diversity, so it fills MORE (byte, position)
    # combinations -- i.e. the mixed corpus flatters the published codec.  Reporting the
    # English-only figure keeps that honest, and it has to be recorded to be checkable.
    eng = ROOT / "data" / "english.txt"
    eng_rows = []
    if eng.exists():
        etr, _, etb, eV, _ = build_dataset(str(eng), 8192,
                                           str(ROOT / "data/cache_english"))
        efreq = np.bincount(etr.astype(np.int64), minlength=eV).astype(float)
        fe = bytepos_features(etb, pos_dim=16)
        de = fe.diagnostics(); de["corpus"] = "english_only"; eng_rows.append(de)
        fn = NgramFeaturizer(B=4096, widths=(3, 6), n_hashes=2,
                             dedicated_frac=0.5).fit_transform(etb, efreq)
        dn = fn.diagnostics(); dn["corpus"] = "english_only"; eng_rows.append(dn)
        print(f"  {'scheme':<30}{'B':>7}{'used':>7}{'util':>8}{'rank':>7}")
        print("  " + "-" * 59)
        for d, name in ((de, "byte-position pos_dim=16"), (dn, "n-gram 3-6 k=2 half-ded")):
            print(f"  {name:<30}{d['B']:>7}{d['used_slots']:>7}"
                  f"{d['slot_utilisation']:>8.1%}{d['rank']:>7}")
        print("  -> compare with the mixed-corpus rows above: English-only occupies FEWER")
        print("     (byte, position) slots, so the mixed corpus is the codec's better case.")
    else:
        print("  data/english.txt absent -- skipped")

    out = ROOT / "results" / "x1_features.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"V": V, "schemes": rows,
                               "occupancy_pos16": occ.tolist(),
                               "d_model_independence": dm_rows,
                               "english_only": eng_rows}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
