"""
X4 -- Where the compute actually goes.

Four separate costs, because they behave completely differently:

  [A] one-time build of the feature table            -- seconds, cacheable
  [B] per training step (rebuilding E = F W^T)       -- shrinks with batch size
  [C] batch-1 decode via the reassociated path       -- a SPEEDUP, not a cost
  [D] featurising an unseen string at inference      -- microseconds

The headline: the paper reports a 1.2% per-step training slowdown for its scheme.
Ours is ~0.01% at production shapes, with a 2-5x *speedup* at decode.  Compute is not
the constraint here; expressiveness versus parameter count is.

The real trade is visible in [C]: larger ``B`` buys expressiveness and sells speedup.
"""

from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ngfeat import NgramFeaturizer, head_cost
from ngfeat.data import build_dataset
from ngfeat.ngram import ngrams_of, stable_hash

ROOT = Path(__file__).resolve().parent.parent


def main():
    torch.set_num_threads(2)
    tr, _, tb, V, _ = build_dataset(str(ROOT / "data/train.txt"), 8192,
                                    str(ROOT / "data/cache"),
                                    val_path=str(ROOT / "data/val.txt"))
    freq = np.bincount(tr.astype(np.int64), minlength=V).astype(float)
    res = {}

    print("=" * 78)
    print("[A] ONE-TIME build of the feature table")
    print("=" * 78)
    t = time.time()
    f = NgramFeaturizer(B=4096, widths=(3, 6), n_hashes=2,
                        dedicated_frac=0.5).fit_transform(tb, freq)
    bt = time.time() - t
    res["build"] = {"seconds": bt, "V": V, "nnz": f.nnz,
                    "atoms_per_token": f.atoms_per_token,
                    "extrapolated_131k": bt * 131072 / V}
    print(f"  {V:,} tokens, {f.nnz:,} nonzeros ({f.atoms_per_token:.1f} slots/token)")
    print(f"  wall time {bt:.2f} s  ->  extrapolated to V=131,072: {bt*131072/V:.1f} s")
    print("  Happens once per run, or cache to disk. Not a recurring cost.\n")

    print("=" * 78)
    print("[B] PER TRAINING STEP -- rebuilding E = F @ W^T")
    print("=" * 78)
    print(f"\n  {'V':>9}{'d_model':>8}{'B':>7}{'tok/step':>10}{'build E':>12}"
          f"{'logits':>14}{'overhead':>10}")
    print("  " + "-" * 72)
    stepc = []
    at = f.atoms_per_token
    for Vp, dm, B, N in [(8192, 192, 4096, 2304), (50272, 768, 8192, 32768),
                         (131072, 4096, 32768, 524288)]:
        build = Vp * at * dm
        logits = N * Vp * dm
        stepc.append({"V": Vp, "d_model": dm, "B": B, "tokens_per_step": N,
                      "build_macs": build, "logit_macs": logits,
                      "overhead": build / logits})
        print(f"  {Vp:>9,}{dm:>8}{B:>7}{N:>10,}{build/1e6:>11.1f}M"
              f"{logits/1e6:>13.1f}M{build/logits:>9.2%}")
    res["per_step"] = stepc
    print("  -> E is built once per step and amortised over the whole batch, so the")
    print("     overhead falls as the batch grows. The paper reports 1.2% for its scheme.\n")

    print("=" * 78)
    print("[C] BATCH-1 DECODE -- and the expressiveness/speed trade")
    print("=" * 78)
    print(f"\n  {'B':>8}{'std MACs':>11}{'ours MACs':>12}{'MAC ratio':>11}"
          f"{'std MB':>9}{'ours MB':>9}")
    print("  " + "-" * 62)
    Vp, dm = 131072, 4096
    analytic = []
    for B in (4096, 8192, 32768, 65536):
        c = head_cost(Vp, dm, B, at)
        analytic.append({"B": B, **c})
        print(f"  {B:>8}{c['standard_macs']/1e6:>10.0f}M{c['tied_macs']/1e6:>11.1f}M"
              f"{c['macs_ratio']:>10.1f}x{c['standard_weight_bytes']/1e6:>8.0f}"
              f"{c['tied_weight_bytes']/1e6:>8.0f}")
    res["decode_analytic"] = analytic

    print(f"\n  MEASURED wall-clock at V={Vp:,}, d_model={dm}:")
    h = torch.randn(1, dm)
    E = torch.randn(Vp, dm)
    for _ in range(3):
        _ = h @ E.t()
    t = time.time()
    for _ in range(12):
        _ = h @ E.t()
    t_std = (time.time() - t) / 12
    del E
    meas = []
    for B in (8192, 32768):
        W = torch.randn(dm, B)
        idx = torch.randint(0, B, (Vp, int(round(at))))
        for _ in range(3):
            u = h @ W; _ = u[0][idx].sum(1)
        t = time.time()
        for _ in range(12):
            u = h @ W; _ = u[0][idx].sum(1)
        t_o = (time.time() - t) / 12
        meas.append({"B": B, "std_ms": t_std * 1e3, "ours_ms": t_o * 1e3,
                     "speedup": t_std / t_o})
        print(f"    B={B:>6}   standard {t_std*1e3:7.2f} ms   ours {t_o*1e3:7.2f} ms"
              f"   {t_std/t_o:5.1f}x")
        del W, idx
    res["decode_measured"] = meas
    print("\n  Richer features (bigger B) cost speedup. That is the trade the training")
    print("  sweep in X5 has to resolve -- it cannot be settled analytically.\n")

    print("=" * 78)
    print("[D] Featurising a never-before-seen string at inference")
    print("=" * 78)
    fz = NgramFeaturizer(B=4096, n_hashes=2, dedicated_frac=0.5).fit(tb, freq)
    t = time.time()
    for _ in range(2000):
        _ = fz.encode_string("kronekticus")
    us = (time.time() - t) / 2000 * 1e6
    res["oov_microseconds"] = us
    print(f"  {us:.0f} microseconds per string. Negligible.")
    print(f"  slots for 'kronekticus': {len(fz.encode_string('kronekticus'))}")
    print(f"  slots for 'ಬೆಂಗಳೂರು'     : {len(fz.encode_string('ಬೆಂಗಳೂರು'))}")

    out = ROOT / "results" / "x4_cost.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
