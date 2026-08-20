"""
X0 -- Build the corpus and tokenizer cache.

Run this first.  Everything else (x1..x6) expects ``data/train.txt``,
``data/val.txt`` and the tokenizer cache under ``data/cache/`` to exist.

    python experiments/x0_build_data.py

Two details that are easy to get wrong and were both bugs at some point:

1. **train and val are generated independently.**  An earlier version held out the
   *tail* of a single generated corpus as validation.  Because the generator draws
   sentences from a fixed template pool, the tail was statistically identical to the
   head for the synthetic domains but not for the English domain, giving train 2.87 /
   val 6.01 -- a split artefact, not a model result.  Here the two are separate draws:
   a different RNG seed *and* a different slice of the English source
   (``english_offset``).  Residual overlap is measured in x3 and reported: 14.0% of
   60-character windows recur, 3.0% at 120 characters, 0.0% at 300.

2. **The English source is downloaded once** into ``data/english.txt``.  If the machine
   has no network, drop any plain-text English file at that path before running and the
   download is skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ngfeat.corpus import build_corpus
from ngfeat.data import build_dataset, ensure_english

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-mb", type=float, default=9.0)
    ap.add_argument("--val-mb", type=float, default=1.2)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--force", action="store_true", help="rebuild even if files exist")
    args = ap.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    eng = DATA / "english.txt"
    print(f"[1/3] English source -> {eng}")
    ensure_english(str(eng))
    n = len(eng.read_text(errors="ignore"))
    print(f"      {n:,} characters")

    train, val = DATA / "train.txt", DATA / "val.txt"
    if args.force or not train.exists():
        print(f"[2/3] train corpus ({args.train_mb} MB) -> {train}")
        build_corpus(str(eng), str(train), args.train_mb, seed=1)
    else:
        print(f"[2/3] {train} exists (use --force to rebuild)")

    if args.force or not val.exists():
        # Independent draw: different seed AND a disjoint slice of the English source.
        print(f"[2/3] val corpus ({args.val_mb} MB) -> {val}")
        build_corpus(str(eng), str(val), args.val_mb, seed=99999,
                     english_offset=int(n * 0.9))
    else:
        print(f"[2/3] {val} exists (use --force to rebuild)")

    print(f"[3/3] BPE vocab {args.vocab} + id cache -> {DATA / 'cache'}")
    tr, va, tb, V, _ = build_dataset(str(train), args.vocab, str(DATA / "cache"),
                                     val_path=str(val))
    print(f"      train {len(tr):,} ids   val {len(va):,} ids   |V| = {V:,}")
    print("\ndone -- now run experiments/x1_features.py .. x6_report.py")


if __name__ == "__main__":
    main()
