# Walkthrough: "The teacher goes to school", end to end

Every number and string below is printed by `trace_example.py` in this folder. Run it to
reproduce:

```bash
python trace_example.py
```

The purpose of this document is to answer two questions concretely:

1. What happens, step by step, when this sentence goes through the model?
2. What exactly is the relationship between the **tokenizer** and the **n-grams**?

---

## The relationship between tokenizer and n-grams, in one paragraph

They operate at two different stages and never compete.

The **tokenizer** decides *how the sentence is cut into units the model processes*. That is a
sequence-level decision, and it happens once, before anything else. Its output is a list of
integer ids. The n-gram featuriser has no say in this and does not change it.

The **n-grams** decide *what each id's vector is built out of*. That is a vocabulary-level
decision. It never touches the sentence — it walks the tokenizer's own vocabulary file, one
entry at a time, and decides which learnable slots each entry draws from.

So the pipeline is:

```
sentence ──tokenizer──> ids ──────────────────────> model
                         │
                         │  (ids are array indices into E)
                         ▼
                     E : (|V|, d_model)
                         ▲
                         │  built once at startup
   tokenizer's vocab file ──n-grams──> slots ──W_proj──> E
```

The tokenizer is consulted **twice, for two different things**: once per sentence to get ids,
and once at startup to get the id → surface-string table. It is that second use — the
decode table every tokenizer already ships — that the n-gram featuriser reads.

A useful way to say it: **the tokenizer chooses the vocabulary; n-grams choose the
parameterisation of that vocabulary.** You could swap in a different tokenizer and this
scheme would work unchanged, because it only ever asks "what string does id *v* stand for?"

---

## Step 1 — Tokenizer: text becomes integers

```
'The teacher goes to school'
  ->  [838, 7635, 7162, 333, 2056]

26 characters  ->  5 tokens

    id   surface (vocab file)   true bytes      corpus count
   838   'The'                  b'The'                1,855
  7635   'Ġteacher'             b' teacher'              28
  7162   'Ġgoes'                b' goes'                 31
   333   'Ġto'                  b' to'               13,921
  2056   'Ġschool'              b' school'              178
```

Three things to notice, because each one matters later.

**The ids are arbitrary labels.** 7635 and 7162 are adjacent words in the sentence but their
ids are unrelated; 838 and 333 are similar numbers and mean unrelated things. Nothing may
ever treat an id as a *quantity*. It is a row index and nothing more.

**`Ġ` is the tokenizer's printable stand-in for a leading space.** The true bytes are
`b' teacher'`. We convert the surface back to real bytes before featurising — if you n-gram
the literal string `'Ġteacher'` you get atoms containing `Ġ`, which no other tokenizer would
agree with.

**Look at the corpus counts.** `' to'` occurs 13,921 times; `' teacher'` occurs **28** times.
A private embedding row for `' teacher'` would be trained by 28 gradient signals in the entire
run. This lopsidedness is the whole reason the rest of the pipeline exists — and 75% of this
vocabulary occurs fewer than 100 times.

---

## Step 2 — Each vocabulary entry becomes a set of character n-grams

This is the build step. It runs **once at startup**, over the vocabulary, not over the
sentence.

Take id 7635. Its surface bytes are `b' teacher'`, which decode to the characters
`' teacher'`. Wrap it in boundary markers and slide windows of width 3 to 6:

```
padded:  '< teacher>'         (10 characters)

  n=3:   '< t'  ' te'  'tea'  'eac'  'ach'  'che'  'her'  'er>'
  n=4:   '< te' ' tea' 'teac' 'each' 'ache' 'cher' 'her>'
  n=5:   '< tea' ' teac' 'teach' 'eache' 'acher' 'cher>'
  n=6:   '< teac' ' teach' 'teache' 'eacher' 'acher>'
  whole: '< teacher>'

  = 27 distinct atoms
```

The `<` and `>` markers keep the one piece of positional information that is worth keeping:
whether a fragment touches a token edge. `'< t'` means "starts with a space then t";
`'er>'` means "ends in *er*" — which is what makes it a suffix atom rather than a random
substring.

The full sentence:

| id | surface | atoms |
|---|---|---|
| 838 | `'The'` | 6 |
| 7635 | `' teacher'` | 27 |
| 7162 | `' goes'` | 15 |
| 333 | `' to'` | 6 |
| 2056 | `' school'` | 23 |

Short tokens produce few atoms, long ones produce many. There is **no length cap** — a longer
token simply yields more atoms. (This is one of the differences from the published
byte-position codec, which must fix a maximum length in advance and truncate beyond it.)

---

## Step 3 — Atoms become slot indices

There are 50,946 distinct n-grams in this vocabulary but only `B = 4096` slots, so atoms must
share. How they share is a design decision, and it is split in two:

```
dedicated slots (one atom each, collision-free):   0 .. 2047
hashed slots    (2 hashes per atom, shared):    2048 .. 4095
```

The most frequent 2048 atoms — frequency-weighted by how often the *tokens containing them*
actually occur — get a private slot. Everything else is hashed twice into the remaining half.
For `' teacher'`:

```
  ' te'        -> slot [1768]           DEDICATED
  '< t'        -> slot [0]              DEDICATED    (most frequent atom in the corpus)
  '< te'       -> slot [1769]           DEDICATED
  'ach'        -> slot [297]            DEDICATED
  'ache'       -> slot [411]            DEDICATED
  'che'        -> slot [344]            DEDICATED
  'eac'        -> slot [1004]           DEDICATED
  'er>'        -> slot [20]             DEDICATED
  'her'        -> slot [254]            DEDICATED
  'her>'       -> slot [576]            DEDICATED
  ' tea'       -> slots [3264, 4064]    hashed
  ' teac'      -> slots [2695, 2747]    hashed
  ' teach'     -> slots [2749, 2999]    hashed
  'acher'      -> slots [2059, 3254]    hashed
  'cher'       -> slots [2181, 3304]    hashed
  'teach'      -> slots [2571, 3396]    hashed
  '< teacher>' -> slots [2639, 3736]    hashed
  ...
```

Common English structure (`'her'`, `'er>'`, `'ach'`) lands in collision-free slots; the
distinctive, rarer atoms are hashed. Two hashes per atom rather than one is what drives
token-level signature collisions to **zero** on this vocabulary.

Result for id 7635: **44 slots of 4096 active — 1.07% dense.**

That sparsity is not incidental; step 5 depends on it.

---

## Step 4 — Slots become the embedding vector

Only now does a learned parameter appear. One matrix:

```
W_proj : (4096, 192)  =  786,432 parameters      <-- the only learned tensor
free table would be (8192, 192) = 1,572,864      <-- 2.0x more
```

The embedding matrix is *computed*, not stored:

```
E = z(F) @ W_proj          shape (8192, 192)
```

`F` is the sparse 0/1 slot-membership matrix from step 3 and `z(·)` is the row
normalisation. `E` comes out the *exact shape of `nn.Embedding.weight`* — which is the
observation the whole tying argument rests on, and is what the paper's §3.5 gets wrong when
it compares `W_proj`'s shape to the vocabulary.

Concretely, `E[7635]` is the (scaled) sum of 44 rows of `W_proj`.

At runtime the forward pass is:

```
E[[838, 7635, 7162, 333, 2056]]  ->  (5, 192)
```

A plain gather. **No strings, no hashing, no n-grams in the hot path** — all of that happened
once at startup. The per-step cost is identical to `nn.Embedding`.

---

## Step 5 — Output side: the same matrix, used backwards

The model body turns those 5 vectors into a prediction `h` (192 numbers). To score the whole
vocabulary a normal model needs a second stored matrix of `(8192, 192)`. Here it doesn't —
the same `W_proj` generates it. Two mathematically identical routes:

```
logit_scale (calibrated once at init): 1.2820

dense path : build E = z(F) @ W_proj, then h @ E.T      -> (1, 8192)
assoc path : u = h @ W_proj once, then gather-add       -> (1, 8192)

max abs difference: 7.451e-09   (relative 2.9e-07)   -- float32 rounding only
```

The **assoc path** is the interesting one, and it is just associativity. Token *v*'s logit is

```
⟨h, E[v]⟩ = ⟨h, (Σ_{s ∈ slots(v)} W_proj[s])⟩ = Σ_{s ∈ slots(v)} ⟨h, W_proj[s]⟩
```

So compute `u = h @ W_proj` **once** (4096 numbers), then each token's logit is a sum of ~44
entries of `u`. You never build the 8192×192 matrix. Because the features are sparse this is
*cheaper* than an ordinary output layer, not merely equal — at production shape the report
measures the MAC and weight-traffic reduction.

`logit_scale` is not cosmetic. Row-normalised features make `E`'s rows far larger than a
standard initialisation, and without this one scalar the initial loss is ~139 instead of
~9. It is calibrated once at init and then learned.

---

## Step 6 — What the sharing actually buys

The point of all of this, measured on the sentence's own words:

```
' teacher'  vs  ' teacher'    44/44 shared   Jaccard 1.000
' teacher'  vs  ' teachers'   36/44 shared   Jaccard 0.610
' teacher'  vs  ' teach'      23/44 shared   Jaccard 0.442
' teacher'  vs  ' teaching'   23/44 shared   Jaccard 0.307
' teacher'  vs  ' school'      1/44 shared   Jaccard 0.012
' teacher'  vs  ' goes'        0/44 shared   Jaccard 0.000
' teacher'  vs  ' table'       1/44 shared   Jaccard 0.014
```

Two properties, both holding **before a single gradient step**:

- Related forms overlap heavily. Every update to `' teacher'` (28 occurrences) also improves
  36 of the 44 slots that `' teachers'` reads. The rare token is trained by its relatives.
- Unrelated words overlap essentially not at all. `' goes'` shares zero slots, and
  `' table'` — which shares the letters *t*, *a*, *b*… — shares one. The encoding is not
  fooled by superficial letter overlap, because atoms are contiguous ordered substrings, not
  individual characters at positions.

That second row is exactly where the published byte-position codec fails: it rates
`compute`/`commute` as 86% identical while rating `run`/`' run'` as 0% identical.

---

## The whole thing on one page

| step | when | input | output | learned? |
|---|---|---|---|---|
| 1. tokenize | per sentence | text | `[838, 7635, …]` | no |
| 2. id → surface → n-grams | **once, at startup** | vocab file | 27 atoms for id 7635 | no |
| 3. atoms → slots | **once, at startup** | atoms | 44 indices in `[0, 4096)` | no |
| 4. slots → `E` | once per step (or cached) | `F`, `W_proj` | `(8192, 192)` | **`W_proj`** |
| 5. `h` → logits | per token generated | `h`, `W_proj` | 8192 scores | same `W_proj` |

Steps 1–3 are fixed bookkeeping. Step 4 holds the only parameters. Step 5 reuses them, which
is why the output matrix disappears from the parameter count entirely.
