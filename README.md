# Character n-grams for tied Kronecker-style embeddings

A controlled study of what a language model's input and output embeddings should be
computed **from**, and whether both can share one small matrix instead of two big ones.

The starting point is a parameter-efficiency proposal
([arXiv:2605.29459](https://arxiv.org/abs/2605.29459)) that replaces the learned embedding
table with a fixed map from a token's bytes into a sparse feature vector, plus one small
learned projection. This repo asks two questions the proposal leaves open: **which features**,
and **can the output layer be generated from the same matrix rather than stored**.

See `report.html` for the full write-up with charts; this README is the working reference.
For a concrete end-to-end trace of one sentence through every stage — tokenizer, n-grams,
slots, projection, output logits — see **`WALKTHROUGH.md`**, reproducible with
`python trace_example.py`.

---

## TL;DR

> The byte-position codec's problem is not that it is byte-level. It is that
> `(byte value, position)` is a nearly-empty feature space — it leaves 76% of its own
> slots unused. Hashed character n-grams at the same storage budget fill every slot,
> and at **identical parameter count** they train to **0.19 nats lower** validation loss.

Swap the features, keep everything else — the tying, the reassociation speedup, the
sparse-matmul machinery:

| | byte-position (paper) | hashed n-grams |
|---|---|---|
| feature slots used (mixed corpus, B=4096) | 982 / 4096 (**24%**) | 4096 / 4096 (100%) |
| effective rank | **943** | **3246** |
| **val loss at matched 794,625 i/o params** | **3.247** | **3.055** |
| `run` vs ` run` (same word) | **0.00** | 0.50 |
| `nation` vs `creation` | **0.00** | 0.56 |
| `compute` vs `commute` (unrelated) | **0.86** | 0.32 |
| English separation (n-grams 3–6 / + identifier split) | **−0.004** | +0.303 / +0.361 |
| Code separation (n-grams 3–6 / + identifier split) | **−0.117** | +0.080 / +0.275 |
| truncation | Tamil plurals overflow at 32 bytes | none |
| z-norm rank-1 correction needed | yes (a silent-bug hazard) | no |

Negative separation means the scheme rates *look-alikes as more related than true
relatives*. The paper's codec does exactly that on English and on code.

### Training results (2 seeds, 800 steps, identical bodies/data/schedule)

| arm | i/o params | val loss | vs `bpe_tied` |
|---|---|---|---|
| `bpe_untied` | 3,145,728 | 2.7752 ± 0.0158 | −0.201 |
| `bytepos_untied` (the published config) | 2,359,296 | 2.9121 ± 0.0057 | −0.064 |
| **`ngram_tied` B=8192** | 1,581,057 | **2.9936 ± 0.0063** | −0.018 |
| `bpe_tied` (baseline) | 1,572,864 | 2.9760 ± 0.0264 | — |
| **`ngram_tied` B=4096** | **794,625** | **3.0552 ± 0.0080** | +0.079 |
| `bytepos_tied` | 794,625 | 3.2467 ± 0.0010 | +0.271 |
| **`ngram_tied` B=2048** | **401,409** | **3.2085 ± 0.0158** | +0.233 |

Read the two rows at **794,625 params**: same parameter count, same everything, features
swapped — **n-grams win by 0.191 nats**. And `ngram_tied` B=2048 beats `bytepos_tied` while
using **half** its parameters. That is the load-bearing prediction, confirmed.

At the other end, `ngram_tied` B=8192 slightly *beats* a full tied BPE table at matched
parameter count (2.994 vs 2.976 — within about one seed-sigma, so call it a tie).

---

## 0. Notation

Every symbol used below, defined once. `atom` and `B` carry most of the argument.

| symbol | meaning | here |
|---|---|---|
| `\|V\|` | **vocabulary size** — distinct tokens the tokenizer can emit | 8,192 |
| `d_model` | **model width** — length of every hidden vector | 192 |
| `E` | **embedding matrix**, `(\|V\|, d_model)`. Row *v* is token *v*'s vector. Normally stored; here computed | (8192, 192) |
| **atom** | **one indivisible surface feature of a token, and the unit of parameter sharing.** Two tokens sharing an atom share the parameters behind it. The paper's atom is a *(byte value, position)* pair; this work's is a *character substring*. Choosing the atom is the whole design decision | 27 for `' teacher'` |
| **slot**, `B` | **a slot is one addressable feature position; `B` is how many exist.** Atoms map into slots, and since atoms outnumber slots several share one. `B` sets the parameter saving | `B` = 4,096 |
| `f_v` | **feature vector** of token *v*: length-`B`, marking occupied slots. Sparse | 44 non-zeros for id 7635 |
| `F` | **feature matrix** `(\|V\|, B)` stacking every `f_v`. Fixed at startup, never learned | (8192, 4096) |
| `W_proj` | **the learned projection** `(B, d_model)`. Row *s* is slot *s*'s contribution. The *only* learned tensor in the embedding and output layers | (4096, 192) = 786,432 |
| `α_v` | **per-token scale** `1/√\|slots(v)\|`, so long tokens don't get larger embeddings for being long | 0.1508 for id 7635 |
| `β_v` | **offset coefficient**, non-zero only for the paper's z-normalised codec. Identically zero here | 0 |
| `k` | **hashes per atom** — an atom without a dedicated slot is written to `k` hashed slots | 2 |
| **tying** | using one matrix for both input embedding and output logits | §4 |
| `rank(F)` | **capacity** — dimension of the space of vocabulary-scoring functions realisable. A stored table has rank `\|V\|` | 3,246 vs 943 |
| **nats** | cross-entropy in natural-log units; perplexity = `e^loss`. A 0.19-nat gap is a 1.21× perplexity ratio | — |

`E[v] = α_v · Σ_{s ∈ slots(v)} W_proj[s]` — the whole mechanism in one line. `WALKTHROUGH.md`
traces it end to end on a real sentence.

---

## 1. The intuition

### What the paper's atom is

`(byte value, position)` — *"the letter `r` at position 0."* Position is baked in.

Consequences, all measured:

- A leading space shifts every byte to a new slot, so `run` and ` run` — the same word —
  share **zero** atoms.
- `-tion` sits at positions 3–5 in `nation` and 5–7 in `creation`, so those share
  **zero** atoms.
- Meanwhile `compute` and `commute` differ in one byte, so they share **6 of 7** atoms
  despite being unrelated words.

Three cases, three wrong answers.

### Why split the token at all?

In "The teacher goes to school" each word is already exactly what it should be, so why cut
it up? Because **n-grams are not a representation of meaning — they are an addressing scheme
for parameter sharing.** The question they answer is not "how do I break up `teacher`" but
"when the model learns something about `' teacher'`, which *other* tokens should benefit?"

Set the widths so only the whole-token atom survives, and you get:

| features | atoms/token |
|---|---|
| n-grams 3–6 + whole token | 15.5 |
| **whole token only (no splitting)** | **1.0** |

One atom per token, never shared. That *is* a plain embedding table — the thing being
replaced. **Without splitting there is no sharing, and without sharing there is no parameter
saving**, because `B` would have to equal `|V|`.

With splitting, `' teacher'` shares atoms with **80 other tokens** in this vocabulary:

```
' teachers' (22 shared)   ' teach' (14)   ' teaching' (14)
' teams' (6)   ' reached' (6)   'cher' (6)   ' together' (4)
```

Every gradient step on `' teacher'` also improves the features `' teachers'` uses. That
matters because **most of a vocabulary is rare**:

| tokens occurring… | count | share of vocab |
|---|---|---|
| < 10 times | 850 | 10% |
| < 100 times | 6,122 | **75%** |
| < 1,000 times | 7,780 | 95% |

A private row for a token seen 5 times is trained by 5 gradient signals, forever. A shared
n-gram slot is trained by every token that contains it.

### Does anything change at 100–200K vocabulary?

Yes, and one earlier assumption of ours was wrong. We expected the number of distinct
n-grams to grow *sublinearly* with `|V|`, which would let `B/|V|` shrink at scale. Measured
on the same corpus at four vocabulary sizes, it does not:

| \|V\| | distinct n-grams | ratio to \|V\| | mean chars/token | atoms/token |
|---|---|---|---|---|
| 4,096 | 23,959 | 5.85 | 4.22 | 11.7 |
| 8,192 | 50,946 | 6.22 | 5.19 | 15.6 |
| 16,384 | 101,151 | 6.17 | 6.15 | 19.4 |
| 32,768 | 191,246 | 5.84 | 6.80 | 22.0 |

Growth exponent **1.00** — essentially linear, with the ratio flat near 6×. So the saving is
the ratio `B/|V|`, and it does **not** improve for free with scale:

| \|V\| | d_model | full table | B = V/2 | B = V/4 |
|---|---|---|---|---|
| 8,192 | 192 | 1.6M | 0.8M | 0.4M |
| 131,072 | 4,096 | 536.9M | 268.4M | 134.2M |
| 200,000 | 4,096 | 819.2M | 409.6M | 204.8M |

**What genuinely changes at scale:**

- Sharing gets richer — atoms/token rises 11.7 → 22.0.
- The rare-token tail grows, which strengthens the sharing argument above.
- Cost rises slightly: a larger `|V|·L̄` term and a wider padded index tensor.
- The byte-position baseline improves somewhat, in fairness: as tokens lengthen it reaches
  deeper positions, so its utilisation goes 24% → 27% → 31% across `|V|` = 8K → 32K. Still
  under a third of its slots.

**Untested:** whether `B/|V|` can be pushed below 0.5 at large `|V|`. Larger vocabularies
have more inter-token redundancy so it plausibly can, but that needs training runs at 50K+
vocabulary, which this study does not have.

### The model only sees integers — so where do characters come from?

A tokenizer turns text into integer ids before any of this runs, so it is fair to ask what a
*character* n-gram has to do with a number. The id is a **lookup key, not the data**. Every
tokenizer ships a vocabulary table mapping id → surface string (that table is how it decodes
its own output); we read it:

```
'The teacher opened the book'  ->  [838, 7635, 3623, 271, 1905]

    id   surface (from vocab file)   true bytes      characters
   838   'The'                       b'The'          'The'
  7635   'Ġteacher'                  b' teacher'     ' teacher'
  3623   'Ġopened'                   b' opened'      ' opened'
   271   'Ġthe'                      b' the'         ' the'
  1905   'Ġbook'                     b' book'        ' book'

id 7635 = ' teacher'  ->  27 n-grams: [' te', '< t', 'ach', 'che', 'eac', 'er>', 'her', 'tea', ...]
```

The integer 7635 is never used *as* a number — only as an array index. That matters, because
ids are arbitrary labels: id 500 and 501 have no relationship, and treating the id as a
quantity would impose structure that does not exist.

**The string work happens once, not per forward pass.** Walking the vocabulary and hashing
its n-grams is a *build step*: 0.5 s for 8,192 tokens, producing a `(|V|, d_model)` matrix.
After that the model does `E[token_id]` — identical to `nn.Embedding`, no strings in the hot
path.

**Tokens that are word fragments are the point, not a problem.** Fragments with related
spellings get related features despite unrelated ids:

| fragment A | fragment B | id A | id B | n-gram similarity |
|---|---|---|---|---|
| `'ment'` | `'ments'` | 891 | 2165 | 0.490 |
| `'ing'` | `'ings'` | 329 | 1417 | 0.387 |
| `'able'` | `'ible'` | 533 | 3602 | 0.300 |
| `'er'` | `'ers'` | 267 | 588 | 0.236 |

A learned table has to discover that `'ment'` and `'ments'` are related from co-occurrence
alone, and for rare fragments it may never see enough data. Here it holds by construction,
before training starts.

### What an n-gram atom is

A **substring** — *"the sequence `run`"*. No position at all.

```
"<run>"  →   <ru   run   un>   <run   run>   <run>
              └─ width 3 ─┘   └ width 4 ┘   whole
```

n-grams are **position-free but order-aware**: `run` and `nur` are different atoms, but
`run` is the same atom wherever it appears. The boundary markers `<` `>` preserve the one
piece of positional information that matters — whether a fragment is at a token edge.

That single change fixes all three cases above.

### Why the capacity difference is so large

`(byte, position)` is brutally skewed. Position 0 sees a couple hundred distinct bytes;
position 12 sees almost none. Summed over positions, only 982 of 4096 combinations ever occur
(743 on English-only text) —
and **doubling `pos_dim` from 16 to 32 changes nothing**, because no token is longer than
16 bytes. It was never a real dial.

n-grams hashed into `B` buckets fill every bucket by construction. Same storage,
**3.4× more independent directions** (rank 3246 vs 943).

---

## 2. Design decisions, each with the measurement behind it

**Widths 3–6 plus the whole token.** Separation peaks near 3–6 and barely improves
beyond, while typo robustness keeps falling. Widths 4+ leave 7% of tokens with *only*
the whole-token atom — a plain hash table with zero generalisation, exactly what we
adopted a character-level scheme to avoid.

**No length limit on tokens.** The published scheme needs a fixed `pos_dim`, because it
allocates 256 slots per representable position; anything longer is truncated and its tail
structure discarded. The n-gram featuriser has **no such parameter and performs no
truncation** — a longer token simply yields more n-grams. Verified: a 40-character token
keeps its whole-token atom and every character is covered.

The only practical consequence is storage shape. Indices are held in a padded `(|V|, A)`
tensor where `A` is the largest atom count in the vocabulary, so one very long token widens
every row. On this vocabulary the longest token is 16 characters, `A` = 105, and the padded
tensor is 6.9 MB against 1.8 MB for CSR — switch to CSR if your vocabulary has outliers.

**Characters, not bytes.** `pos_dim` in the published scheme is a *byte* budget:

| domain | bytes/char | chars in a 32-byte window |
|---|---|---|
| English, code | 1.00 | 32.0 |
| Math / LaTeX | 1.12 | 28.6 |
| **Hindi, Kannada, Tamil, Bengali** | **3.00** | **10.7** |

So Indic scripts get 3× coarser positional resolution, and `புத்தகங்கள்` ("books", 11
chars = 33 bytes) is *already truncated* at the paper's production setting. Character
n-grams remove both problems, and there is no truncation at all — a long token simply
yields more n-grams.

**`surrogateescape` decoding.** BPE splits *bytes*, so a token can hold half a Devanagari
character. `errors='replace'` collapses every distinct broken fragment to the same
`U+FFFD`, silently merging unrelated tokens. `surrogateescape` keeps them distinct and
round-trips exactly.

**Stable hashing, k=2.** Python's builtin `hash()` is salted per process (see §3).
Two blake2b hashes give **zero** token-level collisions; k=1 leaves a handful.

**Frequency-split allocation — and a case where my own metric lied.** Uniform hashing
damages the features that matter most: the top 4096 n-grams carry **70%** of all
occurrences, and under uniform hashing **22%** of them collide with each other at B=8192
(37% at B=4096). So dedicating half of `B` to the frequent head should help.

But the rank proxy says the *opposite*: uniform hashing gives rank 4096 at B=4096, while
half-dedicated gives only 3246 (the frequent n-grams are mutually correlated, so their
private slots add few independent directions, and the tail gets crushed into half the
space). Two heuristics, opposite predictions.

Training settles it in favour of collision-protection:

| B=4096 | rank | val loss |
|---|---|---|
| uniform hashing (`dedicated_frac=0.0`) | **4096** | 3.1307 |
| half-dedicated (`dedicated_frac=0.5`) | 3246 | **3.0552** |

**Rank is a useful diagnostic, not a sufficient one.** Worth remembering before trusting
any single proxy — including the one this repo leans on most.

**`B` scales with vocabulary, not `d_model`.** Fit residual is *identical* across a 8×
change in `d_model`, because expressiveness depends on `rank(F) ≤ min(B, V)`. The paper's
§7 asks whether `D` must grow with `d_model`; that is the wrong axis, and it's measurable.

**Optional identifier splitting.** Code was the one domain where every surface encoder
failed. Splitting on camelCase/snake_case boundaries first lifts separation 0.080 → 0.275.
It is a no-op on non-ASCII text, which took one bug fix to be true (see §3).

**Hashing is the compression mechanism, not a convenience.** There are **50,946** distinct
n-grams in this vocabulary. A collision-free dictionary would need `50,946 × d_model`
= 9.78M parameters — **6.2× more than the 1.57M embedding table it replaces**. `B` must be much smaller
than the distinct n-gram count; collisions are the price of the saving. What you *can*
eliminate for free is collisions that matter.

---

## 3. Three bugs found the hard way

All three are silent. Two were mine.

### `hash()` is not deterministic across processes

```
builtin hash("the")   process 1:  4077023337117516126
                      process 2: -4062418972234125552   ← DIFFERENT
blake2b   ("the")     process 1:  6834963867258796590
                      process 2:  6834963867258796590   ← stable
```

Train with one salt, reload in a fresh process, and every token's features scramble. The
checkpoint becomes noise, with no error message. The hash function and its salts are part
of the model spec, alongside the tokenizer.

### Identifier splitting shreds Indic scripts

My first regex treated every non-ASCII character as its own "other" piece, so Devanagari
text was split one character per piece. Measured effect on Hindi separation: **+0.547 →
−0.001**. An English-only test suite would never have caught it. Fixed by giving non-ASCII
runs their own branch, placed first; there is now a regression test.

### z-normalisation breaks the sparse gather (inherited from the paper)

z-normalising a *sparse* vector makes it dense — the zeros become a small negative
constant — so the exact feature vector is

```
f_v = alpha_v · onehot_support(v)  −  beta_v · 1
```

and the reassociated logit needs a rank-1 correction. Omitting `beta` is *almost*
invisible: the missing term is nearly a constant shift, softmax absorbs it, KL ≈ 0, top-1
agrees. What survives is a residual correlated **r ≈ 0.99 with token byte length** — a
systematic bias for or against tokens by how they are spelled, concentrated on exactly the
long, rare tokens you would least notice.

n-gram features dodge the whole hazard: we normalise by `1/√(#atoms)` and never
z-normalise, so `beta ≡ 0` and the sparse path is exact with no fixup.

---

## 4. What the tying story looks like now

**The head does not care where the features come from.** Any featuriser producing a sparse
token → slot map plugs into the same embedding and the same tied head:

```python
from ngfeat import NgramFeaturizer, SparseFeatureEmbedding, TiedHead

feats = NgramFeaturizer(B=4096, widths=(3, 6), n_hashes=2,
                        dedicated_frac=0.5).fit_transform(token_bytes, token_freq)
emb   = SparseFeatureEmbedding(feats, d_model=192)
head  = TiedHead(emb)                       # no stored output matrix

logits = head(hidden_states)                # (..., V)
```

`E = F @ W_proj` is `(V, d_model)` — the shape of `nn.Embedding.weight` — so tying is a
composition, not a shape match. And because `F` is sparse,
`⟨h, f_v W⟩ = f_v · (W h)`: compute `u = W h` once for the whole vocabulary, then each
logit is a handful of gathered adds.

Costs, measured at `V=131072, d_model=4096`:

| | value |
|---|---|
| one-time feature build | 0.5 s at V=8192 → ~8 s at V=131k |
| per training step overhead | **0.005%** at production shape (amortises over the batch) |
| batch-1 decode, B=8192 | analytic **14.5×** MACs / 13.2× weight bytes; measured **6.0–8.2×** |
| batch-1 decode, B=32768 | analytic 3.9× MACs / 3.8× weight bytes; measured 2.0–3.2× |
| featurising an unseen string | 78 µs |

**Treat the analytic ratios as the figure and the wall-clock as indicative.** Running the
same benchmark four times on this 2-core box gave 5.1×, 8.2×, 6.0× and 6.4× at B=8192
purely from background load — a 1.6× spread across identical runs of identical code. The analytic ratio is deterministic; the milliseconds are not, and a
single measured number would have been misleading. Measured speedup also falls short of
analytic because the gather is memory-bound rather than FLOP-bound.

Note the tension in the last two rows: **larger `B` buys expressiveness and sells
speedup.** That trade is what the training sweep exists to resolve; it cannot be settled
analytically.

---

## 5. Experiments

| script | question | runtime |
|---|---|---|
| `x0_build_data.py` | **Run first:** build the corpus and BPE cache | ~1 min |
| `x1_features.py` | How much capacity does each feature space actually have? | ~5 min |
| `x2_domains.py` | Does it work on English, Indic, code, math? | seconds |
| `x3_integrity.py` | Determinism, collisions, exactness of the fast path | ~3 min |
| `x4_cost.py` | Where does the compute go? | ~2 min |
| `x5_train.py` | Controlled sweep over arms and `B` | ~90 min (CPU) |
| `x6_report.py` | Roll everything into `report.html` | seconds |
| `tests/test_ngfeat.py` | 22 correctness tests | ~4 min |
| `verify.py` | Recheck every central claim against `results/expected.json` | ~5 min |

Six arms, identical bodies / data / batch order / schedule:

| arm | input | output |
|---|---|---|
| `bpe_tied` | `nn.Embedding` | tied to it (baseline) |
| `bpe_untied` | `nn.Embedding` | separate `nn.Linear` |
| `bytepos_untied` | byte-position codec | separate `nn.Linear` ← **the published config** |
| `bytepos_tied` | byte-position codec | generated from it |
| `ngram_tied` | hashed n-grams | generated from it ← **this work** |
| `ngram_untied` | hashed n-grams | separate `nn.Linear` |

Results land in `results/summary.json` and `report.html`.

---

## 6. Layout

```
ngfeat/
  features.py     SparseFeatures -- the interface between featuriser and head
  ngram.py        NgramFeaturizer: widths, stable hashing, frequency-split allocation
  bytepos.py      the paper's codec, expressed as SparseFeatures (for fair comparison)
  head.py         SparseFeatureEmbedding + TiedHead (dense and reassociated paths)
  corpus.py       four-domain toy corpus + cross-domain probe pairs
  data.py         tokenizer training, encoding, token->bytes recovery
  model.py        small GPT, six arms
experiments/
  x0_build_data.py   build the corpus and BPE cache (run first)
  x1 .. x6           capacity, domains, integrity, cost, training, report
tests/
  test_ngfeat.py     22 correctness tests
results/
  expected.json      reference values verify.py checks against
  x*.json, x*.log    recorded outputs of each experiment
data/                corpus + tokenizer cache. NOT in git (31 MB, and
                     x0_build_data.py rebuilds it bit-identically)
requirements.txt      loose bounds the code needs
requirements-lock.txt exact versions the recorded results came from
verify.py         recompute the central claims and check them (see Reproducing)
trace_example.py  the WALKTHROUGH.md trace, runnable
init_git.sh       initialise a local git repo and make the first commit
report.html       self-contained write-up with figures
WALKTHROUGH.md    one sentence traced end to end
```

### Reproducing

Everything runs on CPU; no GPU is required. Tested on Python 3.11.

**Fast path — check the claims without retraining (~5 min).**

```bash
pip install -r requirements.txt
python experiments/x0_build_data.py     # rebuilds data/ (downloads WikiText-2 once)
python tests/test_ngfeat.py             # 22 correctness tests
python verify.py                        # recompute central claims vs results/expected.json
```

`verify.py` recomputes slot counts, matrix ranks, collision counts, the
`E[v] = α·Σ W_proj[s]` identity and the dense-vs-reassociated equivalence, then compares
each to `results/expected.json` and exits non-zero on any mismatch. These are
**version-independent** and checked exactly.

**Full path — reproduce every number in the report (~1 h 40 m).**

```bash
python experiments/x1_features.py        #  ~6 min   capacity / rank
python experiments/x2_domains.py         #  ~1 min   four domains
python experiments/x3_integrity.py       #  ~2 min   determinism, collisions, exactness
python experiments/x4_cost.py            #  ~2 min   cost
python experiments/x5_train.py --all --seeds 2 --steps 800 --split-identifiers
                                         #  ~78 min  14 training runs
python experiments/x5_train.py --only "ngram_tied B=4096" --seeds 1 --steps 800 \
       --split-identifiers --dedicated-frac 0.0 --out results/x5_ablation.json
                                         #  ~6 min   slot-allocation ablation
python experiments/x6_report.py          #  instant  regenerates report.html
python verify.py --full                  # now also checks the training losses
```

`x5_train.py` is resumable: it appends to `results/x5_training.json` and skips
`(label, seed)` pairs already present, so an interrupted sweep can simply be re-run.

**What is and is not reproducible.** Verified by exporting the tracked files to an empty
directory and rebuilding from nothing:

| | reproducible? | note |
|---|---|---|
| `data/train.txt`, `data/val.txt` | **bit-identical** | fixed seeds; md5 verified after a clean rebuild |
| BPE vocabulary (`data/cache/bpe_8192.json`) | **bit-identical** | deterministic given the corpus |
| slot counts, ranks, collisions, exactness | **exact** | integer / algebraic; no hardware dependence |
| training losses | **≤0.0026 nats** on the same environment | a clean-room rerun of all 14 runs matched to ≤0.0026 (12 of 14 exactly). `verify.py` allows ±0.05 as headroom for a different PyTorch build or thread count, not for observed noise |
| wall-clock decode timings | **no** | varies with machine load; the report gives an observed range and treats the analytic MAC ratio as primary |

`requirements.txt` holds the loose bounds the code needs; `requirements-lock.txt` pins the
exact versions the recorded results came from.

The English corpus (WikiText-2) downloads automatically on first run. If the machine has no
network, place any plain-text English file at `data/english.txt` beforehand and the download
is skipped.


---

## 7. Limits

**The non-English corpus is synthetic.** The English portion is real WikiText-2. Indic,
code and math are composed from real stems and suffixes by a small grammar; the sentences
are not fluent. What *is* faithful — and what a character-level featuriser actually sees —
is byte/character ratios per script, genuine morphological sharing, realistic post-BPE
token lengths, and real Unicode combining behaviour. **That supports the feature-space,
collision and truncation measurements. It does not support a claim about multilingual
quality**, and the training numbers should be read with that in mind.

**A leaky-validation trap, how it was fixed, and what leakage remains.** The first attempt
held out the tail of a single corpus. Because the synthetic generators draw from a bounded
template set, the "validation" text was near-duplicate of training: train 2.87 vs val 6.01
after 500 steps. Train and validation corpora are now generated **independently** —
different RNG stream, disjoint English slice.

Residual overlap, measured by sampling random windows of validation text and checking for
verbatim occurrence in training:

| window | found verbatim in train |
|---|---|
| 60 chars | 14.0% |
| 120 chars | 3.0% |
| 300 chars | **0.0%** |

Short spans still recur — unavoidable when generators share stems, suffixes and templates —
but no long passage is duplicated, so the model cannot win by memorising. Reported rather
than claimed to be zero. Worth flagging as a general hazard with synthetic data.

**Validation is easier than training here.** The smaller synthetic val corpus is more
self-similar, so val loss sits *below* train loss. Absolute values are therefore not
comparable to other work. Every arm sees the identical validation set, so the *ranking* is
valid — which is all the comparison needs.

**Scale.** ~2.6M-parameter models, 800 steps. The capacity and cost analyses are analytic
and scale-free; the loss comparison is not.

**Probe pairs are small and hand-built** (5–6 pairs per domain, chosen by me). Enough to
catch a scheme that is actively broken — byte-position going *negative* is not a subtle
signal — not enough to certify a 0.05 difference.

**Hash collisions give up exact invertibility** of an embedding back to its spelling. Little
is lost in practice: that property survives only in untrained networks, because training
reshapes the projection and destroys the isometry sparse recovery depends on (measured
elsewhere: exact byte recovery collapses from 100% to ~13% within a few hundred steps).

**Which corpus each number comes from.** Feature-space figures in the tables above are
measured on this repo's mixed multilingual corpus. English-only is *worse* for the codec —
multilingual text has more byte diversity, so it fills more `(byte, position)` combinations
and is therefore the **kinder** case for the published scheme. Both are recorded in
`results/x1_features.json` (`english_only`), so neither has to be taken on trust:

| corpus | byte-position used / rank | n-gram B=4096 rank | advantage |
|---|---|---|---|
| mixed multilingual (used above) | 982 / 4096 → rank 943 | 3246 | 3.4× |
| English-only | **743 / 4096 (18.1%) → rank 710** | 3488 | **4.9×** |

The headline figures quote the *mixed* corpus throughout — the case least flattering to this
work's own argument.

**One ablation not run.** No configuration here carries the low-rank per-token residual
that `TiedHead` supports, which is known to recover most of the cost of a generated output
matrix. It should help every tied arm; whether it narrows or widens the gap between feature
schemes is untested.

**What would have falsified this.** If the n-gram arms had not beaten `bytepos_tied` at
matched `B`, the capacity diagnosis would be wrong and the fit-residual proxy would be
measuring something that doesn't transfer to training. It was the load-bearing prediction,
and it held (0.191 nats at identical parameter count).

---

## 8. What is claimed, precisely

1. **The paper's feature space is nearly empty** — 24% slot utilisation on this mixed
   corpus, 18.1% on English-only (both recorded in `results/x1_features.json`) — and this, not byte-level encoding per se, is what makes a tied
   head expensive.
2. **Hashed character n-grams fix it at equal storage.** At identical parameter count they
   train to 0.19 nats lower validation loss, and they fix the leading-space,
   suffix-family and false-friend failures as a side effect.
3. **The tying machinery transfers unchanged**, including the reassociation speedup, and
   n-grams additionally remove the z-normalisation correction hazard.
4. **`B` is the real dial and it scales with vocabulary**, not with `d_model`.
5. **Where you spend `B` matters as much as how much you spend** — protecting frequent
   features from collisions beats maximising raw rank.

Not claimed: that any of this holds at 1B+, or that the multilingual results mean anything
beyond feature-space structure.
