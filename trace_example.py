"""Step-by-step trace of one sentence through the whole pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from ngfeat.data import build_dataset, train_tokenizer, id_to_surface, token_surface_to_bytes
from ngfeat.ngram import NgramFeaturizer, ngrams_of, stable_hash, token_bytes_to_chars
from ngfeat.head import SparseFeatureEmbedding, TiedHead

SENT = "The teacher goes to school"
ROOT = Path(__file__).resolve().parent

tr, va, tb, V, _ = build_dataset(str(ROOT/"data/train.txt"), 8192, str(ROOT/"data/cache"),
                                 val_path=str(ROOT/"data/val.txt"))
tok = train_tokenizer(str(ROOT/"data/train.txt"), 8192, str(ROOT/"data/cache/bpe_8192.json"))
surf = id_to_surface(tok)
freq = np.bincount(tr.astype(np.int64), minlength=V).astype(float)

print("="*78)
print("STEP 1  tokenizer: text -> ids")
print("="*78)
enc = tok.encode(SENT)
ids = enc.ids
print(f"  {SENT!r}\n  -> {ids}")
print(f"  {len(SENT)} characters -> {len(ids)} tokens\n")
print(f"  {'id':>6}  {'surface (vocab file)':<24} {'true bytes':<16} corpus count")
for i in ids:
    b = token_surface_to_bytes(surf[i])
    print(f"  {i:>6}  {surf[i]!r:<24} {b!r:<16} {int(freq[i]):>8,}")

print()
print("="*78)
print("STEP 2  ids -> surface strings -> character n-grams  (build step, once)")
print("="*78)
for i in ids:
    b = token_surface_to_bytes(surf[i])
    s = token_bytes_to_chars(b)
    gs = sorted(ngrams_of(s, 3, 6, whole=True))
    print(f"  id {i:>5} = {s!r:<12} -> {len(gs)} n-grams")
    print(f"           {gs}")

print()
print("="*78)
print("STEP 3  n-grams -> slot indices (hashing / dedicated allocation), B = 4096")
print("="*78)
fz = NgramFeaturizer(B=4096, widths=(3,6), n_hashes=2, dedicated_frac=0.5).fit(tb, freq)
print(f"  dedicated slots (collision-free, most frequent n-grams): 0 .. {fz.n_dedicated-1}")
print(f"  hashed slots (2 hashes each, shared):                    {fz.n_dedicated} .. {fz.B-1}\n")
tid = ids[1]
s = token_bytes_to_chars(token_surface_to_bytes(surf[tid]))
print(f"  token id {tid} = {s!r}")
for g in sorted(ngrams_of(s, 3, 6, whole=True)):
    sl = sorted(fz._slots_for(g))
    kind = "DEDICATED" if g in fz.dedicated else f"hashed  h0={stable_hash(g,0)%(fz.B-fz.n_dedicated)+fz.n_dedicated}"
    print(f"    {g!r:<12} -> slots {str(sl):<16} {kind}")
feats = fz.transform(tb)
row = feats.indices[tid][feats.mask[tid]].tolist()
print(f"\n  final feature slots for id {tid}: {len(row)} of {fz.B}  ({len(row)/fz.B:.2%} dense)")
print(f"  alpha={feats.alpha[tid]:.4f}  beta={feats.beta[tid]:.6f}")

print()
print("="*78)
print("STEP 4  slots -> embedding vector,  E[v] = z(f_v) @ W_proj")
print("="*78)
d_model = 192
emb = SparseFeatureEmbedding(feats, d_model)
E = emb.embedding_matrix()
print(f"  W_proj is the ONLY learned tensor here: {tuple(emb.projection.weight.shape)} = {emb.projection.weight.numel():,} params")
print(f"  free table would be: ({V}, {d_model}) = {V*d_model:,} params   ->  {V*d_model/emb.projection.weight.numel():.1f}x")
print(f"  materialised E: {tuple(E.shape)}   (same shape as nn.Embedding.weight)")
x = torch.tensor(ids)
print(f"  forward: E[{ids}] -> {tuple(E[x].shape)}   (a gather; no strings at runtime)")

print()
print("="*78)
print("STEP 5  output side: same W_proj, no stored output matrix")
print("="*78)
head = TiedHead(emb, mode="assoc")
h = torch.randn(1, 1, d_model) * 0.02
flat = h.reshape(-1, d_model)
lo_dense = head._logits_dense(flat)
lo_assoc = head._logits_assoc(flat)
print(f"  logit_scale (calibrated once at init): {head.logit_scale.item():.4f}")
print(f"  dense path : build E = z(F) @ W_proj, then h @ E.T   -> {tuple(lo_dense.shape)}")
print(f"  assoc path : u = h @ W_proj once, then gather-add    -> {tuple(lo_assoc.shape)}")
den = lo_dense.abs().max().item()
print(f"  max abs difference: {(lo_dense-lo_assoc).abs().max().item():.3e}"
      f"  (relative {(lo_dense-lo_assoc).abs().max().item()/den:.2e}) -- same function")
lo_assoc = head(h)
top = lo_assoc[0,0].topk(5)
print(f"  top-5 ids at init: {[ (int(i), surf[int(i)]) for i in top.indices ]}")

print()
print("="*78)
print("STEP 6  what the sharing buys: ' teacher' vs its relatives")
print("="*78)
def sig(word):
    return set(fz.encode_string(word))
base = sig(" teacher")
for w in [" teacher", " teachers", " teach", " teaching", " school", " goes", " table"]:
    o = sig(w)
    print(f"  {w!r:<13} shared slots with ' teacher': {len(base & o):>3} / {len(base):<3}"
          f"  Jaccard {len(base&o)/len(base|o):.3f}")
