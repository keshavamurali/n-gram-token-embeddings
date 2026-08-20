"""
X5 -- Controlled training sweep.

Every arm shares the body, the data, the batch order (same seed -> same sampling) and
the schedule.  Only the input/output pathway differs.  The n-gram arms additionally
sweep ``B``, because ``B`` is the one dial that decides whether this saves anything:
expressiveness rises with ``B`` while the parameter saving and the decode speedup fall.

    python experiments/x5_train.py --all --seeds 2 --steps 800
"""

from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ngfeat import GPT, GPTConfig, NgramFeaturizer, bytepos_features
from ngfeat.data import batcher, build_dataset

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# (label, arm, kwargs)  -- kwargs may carry B / residual_rank
CONFIGS = [
    ("bpe_tied",            "bpe_tied",       {}),
    ("bpe_untied",          "bpe_untied",     {}),
    ("bytepos_untied (V1)", "bytepos_untied", {}),   # label kept for result-file compatibility;
                                                    # displayed as "Byte-position codec, untied"
    ("bytepos_tied",        "bytepos_tied",   {}),
    ("ngram_tied B=2048",   "ngram_tied",     {"B": 2048}),
    ("ngram_tied B=4096",   "ngram_tied",     {"B": 4096}),
    ("ngram_tied B=8192",   "ngram_tied",     {"B": 8192}),
]


def cosine_lr(step, total, base, warmup, floor=0.1):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


def run(label, arm, kw, data, args, feat_cache):
    train_ids, val_ids, token_bytes, V, freq = data
    torch.manual_seed(args.seed_base + kw.get("_seed", 0))
    np.random.seed(args.seed_base + kw.get("_seed", 0))
    seed = kw.get("_seed", 0)

    feats = None
    if arm.startswith("bytepos"):
        feats = feat_cache.setdefault("bytepos", bytepos_features(token_bytes, pos_dim=args.pos_dim))
    elif arm.startswith("ngram"):
        B = kw["B"]
        key = f"ngram{B}"
        if key not in feat_cache:
            feat_cache[key] = NgramFeaturizer(
                B=B, widths=(args.lo, args.hi), n_hashes=args.n_hashes,
                dedicated_frac=args.dedicated_frac,
                split_identifiers=args.split_identifiers).fit_transform(token_bytes, freq)
        feats = feat_cache[key]

    cfg = GPTConfig(vocab_size=V, arm=arm, d_model=args.d_model, n_layer=args.n_layer,
                    n_head=args.n_head, block_size=args.block_size,
                    residual_rank=args.residual_rank, tag=label)
    model = GPT(cfg, features=feats)
    pb = model.param_breakdown()

    get_train = batcher(train_ids, cfg.block_size, args.batch_size, seed=1234 + seed)
    get_val = batcher(val_ids, cfg.block_size, args.batch_size, seed=999)

    decay, nod = [], []
    for _, p in model.named_parameters():
        (decay if p.dim() >= 2 else nod).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": nod, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))

    hist, t0 = [], time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.steps, args.lr, args.warmup)
        x, y = get_train()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            vl = model.estimate_loss(get_val, 10)
            hist.append({"step": step, "train_loss": loss.item(), "val_loss": vl})
            print(f"  [{label} s{seed}] {step:5d}  train {loss.item():.4f}  val {vl:.4f}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)

    final = model.estimate_loss(get_val, 40)
    return {"label": label, "arm": arm, "seed": seed, "B": kw.get("B"),
            "params": pb, "history": hist, "final_val_loss": final,
            "final_val_ppl": math.exp(final), "wall_seconds": time.time() - t0,
            "steps": args.steps,
            "feature_name": feats.name if feats is not None else "nn.Embedding",
            "atoms_per_token": (feats.atoms_per_token if feats is not None else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on config label")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--block-size", type=int, default=192)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--pos-dim", type=int, default=16)
    ap.add_argument("--lo", type=int, default=3)
    ap.add_argument("--hi", type=int, default=6)
    ap.add_argument("--n-hashes", type=int, default=2)
    ap.add_argument("--dedicated-frac", type=float, default=0.5)
    ap.add_argument("--split-identifiers", action="store_true")
    ap.add_argument("--residual-rank", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=80)
    ap.add_argument("--out", default=str(RESULTS / "x5_training.json"))
    args = ap.parse_args()

    torch.set_num_threads(2)
    RESULTS.mkdir(exist_ok=True)
    tr, va, tb, V, _ = build_dataset(str(ROOT / "data/train.txt"), args.vocab,
                                    str(ROOT / "data/cache"),
                                    val_path=str(ROOT / "data/val.txt"))
    freq = np.bincount(tr.astype(np.int64), minlength=V).astype(float)
    data = (tr, va, tb, V, freq)

    configs = CONFIGS if (args.all or not args.only) else [
        c for c in CONFIGS if args.only in c[0]]
    out_path = Path(args.out)
    runs = json.loads(out_path.read_text())["runs"] if out_path.exists() else []
    done = {(r["label"], r["seed"]) for r in runs}
    feat_cache = {}

    for s in range(args.seeds):
        for label, arm, kw in configs:
            if (label, s) in done:
                print(f"skip {label} seed {s}")
                continue
            print(f"=== {label} seed {s} ===", flush=True)
            r = run(label, arm, {**kw, "_seed": s}, data, args, feat_cache)
            runs.append(r)
            out_path.write_text(json.dumps({"runs": runs}, indent=2))
            print(f"  -> val {r['final_val_loss']:.4f}  ppl {r['final_val_ppl']:.1f}"
                  f"  io_params {r['params']['io_total']:,}", flush=True)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
