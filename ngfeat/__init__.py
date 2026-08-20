"""
ngfeat -- character n-gram features for tied Kronecker-style embeddings.

Two questions about parameter-efficient token embeddings, answered by measurement:
**which features** should a fixed token->vector map be built from, and **can the output
layer be generated from the same small matrix** instead of stored.

Findings.  Replacing ``(byte, position)`` atoms with hashed character n-grams is worth
0.19 nats at identical parameter count: on this repo's mixed multilingual vocabulary
(V=8192) the byte-position map occupies only 982 of 4096 slots (rank 943; 743 slots on
English-only text), while n-grams at the same budget fill every slot (rank 3246).
Tying the output layer to the same projection removes the stored output matrix entirely
and, because the features are sparse, makes the logit pass ~14.5x cheaper in MACs at
production shape.
"""
__version__ = "0.3.0"

from .features import SparseFeatures, cosine, pack
from .bytepos import bytepos_features, position_occupancy, utf8_safe_truncate
from .ngram import (NgramFeaturizer, identifier_pieces, ngrams_of, stable_hash,
                    token_bytes_to_chars)
from .head import SparseFeatureEmbedding, TiedHead, head_cost
from .model import ARMS, GPT, GPTConfig

__all__ = ["SparseFeatures", "cosine", "pack", "bytepos_features", "position_occupancy",
           "utf8_safe_truncate", "NgramFeaturizer", "ngrams_of", "stable_hash",
           "identifier_pieces", "token_bytes_to_chars", "SparseFeatureEmbedding",
           "TiedHead", "head_cost", "GPT", "GPTConfig", "ARMS", "__version__"]
