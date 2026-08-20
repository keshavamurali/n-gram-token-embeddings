"""Tokenizer training, corpus encoding, and token->bytes recovery."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ENGLISH_URL = ("https://raw.githubusercontent.com/pytorch/examples/main/"
               "word_language_model/data/wikitext-2/train.txt")

# GPT-2 style byte-level BPE maps raw bytes into a printable unicode alphabet; we need
# the inverse to recover a token's true UTF-8 bytes from its surface string.
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_U2B = {v: k for k, v in _bytes_to_unicode().items()}


def token_surface_to_bytes(tok: str) -> bytes:
    """Surface string -> true UTF-8 bytes (inverting the byte-level BPE alphabet)."""
    if tok is None:
        return b""
    try:
        return bytes(_U2B[c] for c in tok)
    except KeyError:
        return tok.encode("utf-8", "surrogateescape")


def ensure_english(path: str) -> str:
    p = Path(path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ENGLISH_URL, str(p))
    return str(p)


def train_tokenizer(corpus_path: str, vocab_size: int, out_path: str):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    if Path(out_path).exists():
        return Tokenizer.from_file(out_path)
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train([corpus_path], trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(out_path)
    return tok


def id_to_surface(tok) -> List[str]:
    vocab = tok.get_vocab()
    out = [""] * (max(vocab.values()) + 1)
    for s, i in vocab.items():
        out[i] = s
    return out


def _encode_file(tok, path: str, cache: Path, tag: str, vocab_size: int) -> np.ndarray:
    ids_path = cache / f"ids_{tag}_{vocab_size}.npy"
    if ids_path.exists():
        return np.load(ids_path)
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    acc, step = [], 500_000
    for i in range(0, len(text), step):
        acc.extend(tok.encode(text[i: i + step]).ids)
    ids = np.array(acc, dtype=np.uint16)
    np.save(ids_path, ids)
    return ids


def build_dataset(train_path: str, vocab_size: int, cache_dir: str,
                  val_path: str = None,
                  val_frac: float = 0.05) -> Tuple[np.ndarray, np.ndarray, List[bytes], int, object]:
    """
    Returns ``(train_ids, val_ids, token_bytes, vocab_size, tokenizer)``.

    Pass ``val_path`` to use an **independently generated** validation corpus.  That is
    strongly preferred here: the synthetic domains draw from a bounded template set, so
    holding out a tail slice of one corpus leaks -- it produced train 2.87 / val 6.01
    and measured memorisation rather than representation quality.

    The tokenizer is trained on the TRAINING corpus only.
    """
    cache = Path(cache_dir); cache.mkdir(parents=True, exist_ok=True)
    tok = train_tokenizer(train_path, vocab_size, str(cache / f"bpe_{vocab_size}.json"))
    train_ids = _encode_file(tok, train_path, cache, "train", vocab_size)
    if val_path:
        val_ids = _encode_file(tok, val_path, cache, "val", vocab_size)
    else:
        n_val = max(1, int(len(train_ids) * val_frac))
        train_ids, val_ids = train_ids[:-n_val], train_ids[-n_val:]
    token_bytes = [token_surface_to_bytes(s) for s in id_to_surface(tok)]
    return train_ids, val_ids, token_bytes, tok.get_vocab_size(), tok


def batcher(ids: np.ndarray, block_size: int, batch_size: int, seed: int = 0):
    import torch
    rng = np.random.default_rng(seed)

    def get_batch():
        ix = rng.integers(0, len(ids) - block_size - 1, size=batch_size)
        x = np.stack([ids[i: i + block_size] for i in ix]).astype(np.int64)
        y = np.stack([ids[i + 1: i + 1 + block_size] for i in ix]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)

    return get_batch
