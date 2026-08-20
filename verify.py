"""
Self-check: recompute this repo's central claims and compare them to the committed
expectations in ``results/expected.json``.

Why this exists
---------------
``results/*.json`` are outputs.  If a reviewer re-runs the experiments those files are
overwritten, so they cannot also serve as the reference to check against.
``results/expected.json`` is that reference: a small, human-readable snapshot of the
numbers the report actually asserts, with an explicit tolerance on each.

    python verify.py              # structural claims only  (~3 min, no training)
    python verify.py --full       # also check training losses in results/x5_training.json

Exit status is 0 only if every check passes, so this is usable in CI.

Two honest caveats, both stated in the tolerances rather than hidden:

* **Structural claims are exact.**  Slot counts, ranks, collision counts, and the
  dense/reassociated equivalence do not depend on hardware or thread count.  They are
  checked with tolerance 0 (or float epsilon).
* **Training losses reproduce closely but are not guaranteed bitwise.**  A clean-room
  rerun of all 14 runs on the same environment matched to <= 0.0026 nats, 12 of the 14
  exactly.  Across a different PyTorch build, BLAS library or thread count there is no
  such guarantee, so the checked band is +/- 0.05 nats.  That band is headroom for a
  different machine, not for noise observed here: a mismatch outside it means something
  real changed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ngfeat import NgramFeaturizer, bytepos_features            # noqa: E402
from ngfeat.data import build_dataset                            # noqa: E402
from ngfeat.head import SparseFeatureEmbedding, TiedHead         # noqa: E402
from ngfeat.ngram import stable_hash                             # noqa: E402

EXPECTED = ROOT / "results" / "expected.json"

_results: list[tuple[bool, str, str, str]] = []


def check(name: str, got, want, tol=0.0, fmt="{}"):
    """Record one comparison.  ``tol`` is absolute; 0 means exact equality."""
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        ok = abs(got - want) <= tol
    else:
        ok = got == want
    _results.append((ok, name, fmt.format(got), fmt.format(want)))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="also check training losses (needs results/x5_training.json)")
    args = ap.parse_args()

    if not EXPECTED.exists():
        print(f"missing {EXPECTED} -- cannot verify", file=sys.stderr)
        return 2
    exp = json.loads(EXPECTED.read_text())

    torch.set_num_threads(2)
    print("Building vocabulary and features (this is the slow part)...", flush=True)
    train_path = ROOT / "data/train.txt"
    if not train_path.exists():
        print("data/train.txt is missing. Run: python experiments/x0_build_data.py",
              file=sys.stderr)
        return 2
    tr, va, tb, V, _ = build_dataset(str(train_path), exp["vocab_size"],
                                     str(ROOT / "data/cache"),
                                     val_path=str(ROOT / "data/val.txt"))
    freq = np.bincount(tr.astype(np.int64), minlength=V).astype(float)

    # ---- 1. the vocabulary itself ---------------------------------------
    check("vocabulary size", V, exp["vocab_size"])
    check("train tokens", int(len(tr)), exp["train_ids"])
    check("val tokens", int(len(va)), exp["val_ids"])

    # ---- 2. hashing is process-stable -----------------------------------
    # The single most damaging silent failure available here: Python's builtin hash()
    # is salted per process, so a model trained under one salt is meaningless under
    # another.  These constants were recorded on a different process.
    for s, want in exp["stable_hash"].items():
        check(f"stable_hash({s!r})", stable_hash(s, 0), want)

    # ---- 3. capacity of each feature map --------------------------------
    print("Computing feature ranks in float64 (minutes)...", flush=True)
    bp = bytepos_features(tb, pos_dim=16)
    d = bp.diagnostics()
    check("byte-position used slots", d["used_slots"], exp["bytepos_dp16"]["used"])
    check("byte-position rank", d["rank"], exp["bytepos_dp16"]["rank"])

    for key in ("ngram_B4096", "ngram_B8192"):
        e = exp[key]
        f = NgramFeaturizer(B=e["B"], widths=(3, 6), n_hashes=2,
                            dedicated_frac=e["dedicated_frac"]).fit_transform(tb, freq)
        d = f.diagnostics()
        check(f"{key} used slots", d["used_slots"], e["used"])
        check(f"{key} rank", d["rank"], e["rank"])
        check(f"{key} atoms/token", f.atoms_per_token, e["atoms_per_token"], tol=1e-6,
              fmt="{:.4f}")
        if e["B"] == 4096:
            feats4096 = f

    # ---- 4. no token-level collisions at k=2 ----------------------------
    sigs = {frozenset(feats4096.indices[i][feats4096.mask[i]].tolist())
            for i in range(feats4096.V)}
    check("tokens with duplicate signature (k=2)", feats4096.V - len(sigs), 0)

    # ---- 5. the embedding really is a scaled sum of W_proj rows ---------
    emb = SparseFeatureEmbedding(feats4096, exp["d_model"])
    E = emb.embedding_matrix()
    W = emb.projection.weight
    check("embedding matrix shape", tuple(E.shape), (V, exp["d_model"]))
    check("W_proj parameters", W.numel(), exp["ngram_B4096"]["B"] * exp["d_model"])
    tid = exp["trace_token_id"]
    sl = feats4096.indices[tid][feats4096.mask[tid]].tolist()
    a = float(feats4096.alpha[tid])
    check(f"slots for token {tid}", len(sl), exp["trace_slots"])
    check(f"alpha for token {tid}", a, 1.0 / math.sqrt(len(sl)), tol=1e-6, fmt="{:.6f}")
    manual = a * W.detach().t()[sl].sum(0)
    check("E[v] == alpha * sum(W_proj rows)",
          float((E[tid] - manual).abs().max()), 0.0, tol=1e-6, fmt="{:.2e}")

    # ---- 6. the fast output path is exact -------------------------------
    head = TiedHead(emb, mode="assoc")
    h = torch.randn(4, exp["d_model"]) * 0.02
    lo_d, lo_a = head._logits_dense(h), head._logits_assoc(h)
    rel = float((lo_d - lo_a).abs().max() / lo_d.abs().max())
    check("dense vs reassociated logits (relative)", rel, 0.0, tol=1e-5, fmt="{:.2e}")

    # ---- 7. training losses (optional) ----------------------------------
    if args.full:
        p = ROOT / "results/x5_training.json"
        if not p.exists():
            print("--full given but results/x5_training.json is absent; "
                  "run experiments/x5_train.py first", file=sys.stderr)
            return 2
        runs = json.loads(p.read_text())["runs"]
        by: dict[str, list[float]] = {}
        for r in runs:
            by.setdefault(r["label"], []).append(r["final_val_loss"])
        for label, want in exp["val_loss"].items():
            if label not in by:
                _results.append((False, f"val loss {label}", "missing", f"{want:.4f}"))
                continue
            got = sum(by[label]) / len(by[label])
            check(f"val loss {label}", got, want, tol=exp["val_loss_tol"], fmt="{:.4f}")

    # ---- report ----------------------------------------------------------
    wid = max(len(n) for _, n, _, _ in _results)
    print()
    print(f"{'check':<{wid}}  {'got':>14}  {'expected':>14}   ")
    print("-" * (wid + 38))
    for ok, name, got, want in _results:
        print(f"{name:<{wid}}  {got:>14}  {want:>14}   {'ok' if ok else 'FAIL'}")
    bad = [r for r in _results if not r[0]]
    print()
    print(f"{len(_results) - len(bad)}/{len(_results)} checks passed"
          + ("" if not bad else f" -- {len(bad)} FAILED"))
    if not args.full:
        print("(training losses not checked; re-run with --full after x5_train.py)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
