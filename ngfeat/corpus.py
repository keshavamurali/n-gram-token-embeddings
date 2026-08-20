"""
A four-domain toy corpus: English, Indic, code, math/science.

Motivation
----------
English-only data is not enough to judge a byte- or character-level encoder, because the
domains differ in exactly the dimension the encoder operates on:

    domain                     bytes/char   chars that fit in a 32-BYTE window
    English / code                  1.00                 32.0
    Math / LaTeX                    1.12                 28.6
    Hindi / Kannada / Tamil         3.00                 10.7

So the paper's ``d_p = 32`` gives Indic scripts 3x coarser positional resolution than
English, and a Tamil plural like ``புத்தகங்கள்`` (11 chars = 33 bytes) is *already
truncated* at the paper's production setting.  You cannot see that on WikiText.

Honesty about what this is
--------------------------
The English portion is real (WikiText-2).  **The Indic, code and math portions are
synthetically composed** from real stems and real suffixes by a small grammar.  The
sentences are not fluent and a native speaker would find them stilted.

That is a real limitation, and it bounds what the training results can claim.  What
the synthetic text *does* reproduce faithfully -- and what actually matters for a
character-level featuriser -- is the statistical structure the encoder sees:

  * true byte/character ratios per script,
  * genuine morphological sharing (the same stem under many suffixes),
  * realistic token-length distributions after BPE,
  * real Unicode combining behaviour (matras, viramas, ZWJ).

For measuring feature-space capacity, collision behaviour and truncation exposure
that is sufficient.  For claiming multilingual *quality* it is not, and the README
says so.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

# ----------------------------------------------------------------- Indic pieces
HINDI_STEMS = ["पुस्तक", "विद्यालय", "शिक्षक", "छात्र", "नगर", "देश", "भाषा", "कहानी",
               "समय", "काम", "घर", "पानी", "सड़क", "बच्चा", "किताब", "अध्यापक",
               "विज्ञान", "गणित", "संगीत", "चित्र", "मित्र", "परिवार", "सरकार", "कंप्यूटर",
               "अस्पताल", "रेलगाड़ी", "बाज़ार", "किसान", "मज़दूर", "त्योहार", "मंदिर", "नदी",
               "पहाड़", "जंगल", "आकाश", "सूरज", "बारिश", "हवा", "दवा", "खाना", "कपड़ा",
               "गाड़ी", "बिजली", "सपना", "प्रश्न", "उत्तर", "कारखाना", "व्यापार", "न्यायालय"]
HINDI_SUFFIX = ["", "ें", "ों", "का", "की", "के", "में", "से", "पर", "को", "वाला", "ीय",
                "ता", "पन", "कार", "दार", "मंद", "हीन", "पूर्ण", "शील"]
HINDI_VERBS = ["है", "हैं", "था", "थे", "गया", "आया", "करता है", "करती है", "होगा", "रहा है"]
HINDI_FUNC = ["यह", "वह", "और", "लेकिन", "क्योंकि", "एक", "बहुत", "सभी", "कुछ", "फिर"]

KANNADA_STEMS = ["ಪುಸ್ತಕ", "ಶಾಲೆ", "ಮನೆ", "ನೀರು", "ಊರು", "ಭಾಷೆ", "ಕಥೆ", "ಸಮಯ",
                 "ಕೆಲಸ", "ಮಗು", "ಶಿಕ್ಷಕ", "ವಿಜ್ಞಾನ", "ಗಣಿತ", "ಸಂಗೀತ", "ಗೆಳೆಯ", "ಸರ್ಕಾರ",
                 "ಆಸ್ಪತ್ರೆ", "ರೈಲು", "ಮಾರುಕಟ್ಟೆ", "ರೈತ", "ಹಬ್ಬ", "ದೇವಸ್ಥಾನ", "ನದಿ", "ಬೆಟ್ಟ",
                 "ಕಾಡು", "ಆಕಾಶ", "ಸೂರ್ಯ", "ಚಂದ್ರ", "ಮಳೆ", "ಗಾಳಿ", "ಬೆಂಕಿ", "ಪ್ರಶ್ನೆ", "ಉತ್ತರ"]
KANNADA_SUFFIX = ["", "ಗಳು", "ದ", "ಕ್ಕೆ", "ಯಲ್ಲಿ", "ಇಂದ", "ವನ್ನು", "ದಲ್ಲಿ"]
KANNADA_VERBS = ["ಇದೆ", "ಇವೆ", "ಇತ್ತು", "ಮಾಡಿದ", "ಬಂದ", "ಹೋದ", "ಆಗುತ್ತದೆ"]
KANNADA_FUNC = ["ಇದು", "ಅದು", "ಮತ್ತು", "ಆದರೆ", "ಒಂದು", "ಬಹಳ", "ಎಲ್ಲಾ", "ಕೆಲವು"]

TAMIL_STEMS = ["புத்தகம்", "பள்ளி", "வீடு", "தண்ணீர்", "ஊர்", "மொழி", "கதை", "நேரம்",
               "வேலை", "குழந்தை", "ஆசிரியர்", "அறிவியல்", "கணிதம்", "இசை", "நண்பன்",
               "மருத்துவமனை", "ரயில்", "சந்தை", "விவசாயி", "திருவிழா", "கோவில்", "ஆறு",
               "மலை", "காடு", "வானம்", "சூரியன்", "நிலா", "மழை", "காற்று", "கேள்வி", "பதில்"]
TAMIL_SUFFIX = ["", "கள்", "இன்", "க்கு", "இல்", "இருந்து", "ஐ", "ஓடு"]
TAMIL_VERBS = ["உள்ளது", "இருந்தது", "வந்தது", "சென்றது", "ஆகும்", "செய்தது"]
TAMIL_FUNC = ["இது", "அது", "மற்றும்", "ஆனால்", "ஒரு", "மிக", "எல்லா", "சில"]

# ------------------------------------------------------------------ code pieces
CODE_VERBS = ["get", "set", "add", "remove", "update", "delete", "find", "parse",
              "build", "load", "save", "render", "validate", "compute", "fetch"]
CODE_NOUNS = ["User", "Item", "Value", "Config", "Buffer", "Token", "Request",
              "Response", "Session", "Index", "Client", "Server", "Cache", "Model"]
CODE_TYPES = ["int", "float", "str", "bool", "List", "Dict", "Optional", "Tensor"]
CODE_TMPL = [
    "def {v}_{n}(self, {a}: {t}) -> {t}:\n    return self._{n}[{a}]\n",
    "class {N}{M}:\n    def __init__(self, {a}: {t} = None):\n        self.{a} = {a}\n",
    "for {a} in range(len({b})):\n    if {b}[{a}] != {a}:\n        {b}[{a}] = {v}_{n}({a})\n",
    "const {v}{N} = async ({a}) => {{ return await fetch(`/api/{n}/${{{a}}}`); }};\n",
    "if ({a} == NULL || {b}->size == 0) {{ return -EINVAL; }}\n",
    "MAX_{N}_SIZE = 1024\nMIN_{N}_SIZE = 16\n",
    "let mut {a}: Vec<{t}> = {b}.iter().map(|x| x.{v}_{n}()).collect();\n",
    "SELECT {a}, COUNT(*) FROM {n}_table WHERE {b} > 100 GROUP BY {a};\n",
]

# ------------------------------------------------------------------ math pieces
MATH_TMPL = [
    "\\begin{{equation}}\n  \\frac{{\\partial {x}}}{{\\partial {y}}} = \\sum_{{i=1}}^{{n}} \\alpha_i {x}_i\n\\end{{equation}}\n",
    "The {adj} {noun} satisfies $\\nabla^2 {x} + k^2 {x} = 0$ under {adj2} boundary conditions.\n",
    "We estimate $\\hat{{\\theta}} = \\arg\\min_\\theta \\sum_i ({y}_i - f({x}_i;\\theta))^2$.\n",
    "Reaction: {chem1} + {chem2} -> {chem3} + H_2O, with $\\Delta H = -{num} \\, kJ/mol$.\n",
    "Let $X \\sim \\mathcal{{N}}(\\mu, \\sigma^2)$ and define $Z = (X - \\mu)/\\sigma$.\n",
    "{noun} {adj} analysis shows $O(n \\log n)$ complexity for the {adj2} algorithm.\n",
]
MATH_X = ["u", "v", "phi", "psi", "rho", "T", "E", "p"]
MATH_ADJ = ["mitochondrial", "eigenvalue", "asymptotic", "stochastic", "covariant",
            "differentiable", "symmetric", "orthogonal", "hydrothermal"]
MATH_NOUN = ["operator", "manifold", "estimator", "tensor", "spectrum", "gradient",
             "isotope", "enzyme", "polymer", "lattice"]
CHEM = ["H2SO4", "NaOH", "CaCO3", "C6H12O6", "NH3", "KMnO4", "Fe2O3", "CH3COOH"]


def _indic_sentence(rng, stems, suffixes, verbs, func) -> str:
    n = rng.randint(3, 8)
    words = []
    for _ in range(n):
        if rng.random() < 0.25:
            words.append(rng.choice(func))
        else:
            words.append(rng.choice(stems) + rng.choice(suffixes))
    words.append(rng.choice(verbs))
    return " ".join(words) + "।\n"


def _code_snippet(rng) -> str:
    return rng.choice(CODE_TMPL).format(
        v=rng.choice(CODE_VERBS), n=rng.choice(CODE_NOUNS).lower(),
        N=rng.choice(CODE_NOUNS), M=rng.choice(CODE_NOUNS),
        a=rng.choice(["idx", "key", "val", "buf", "cfg", "tmp", "n", "data"]),
        b=rng.choice(["items", "values", "cache", "nodes", "rows"]),
        t=rng.choice(CODE_TYPES))


def _math_snippet(rng) -> str:
    return rng.choice(MATH_TMPL).format(
        x=rng.choice(MATH_X), y=rng.choice(MATH_X),
        adj=rng.choice(MATH_ADJ), adj2=rng.choice(MATH_ADJ),
        noun=rng.choice(MATH_NOUN),
        chem1=rng.choice(CHEM), chem2=rng.choice(CHEM), chem3=rng.choice(CHEM),
        num=rng.randint(10, 900))


DOMAIN_WEIGHTS = {"english": 0.40, "hindi": 0.15, "kannada": 0.10,
                  "tamil": 0.10, "code": 0.15, "math": 0.10}


def build_corpus(english_path: str, out_path: str, target_mb: float = 10.0,
                 seed: int = 0, weights: Dict[str, float] = None,
                 english_offset: int = 0) -> Dict[str, int]:
    """
    Write a mixed-domain corpus and return per-domain byte counts.

    ``seed`` and ``english_offset`` exist so a *validation* corpus can be generated
    completely independently of the training one: a different RNG stream for the
    synthetic domains, and a disjoint slice of real English.

    This matters more than it sounds.  The first attempt held out the tail of a single
    corpus, and because the synthetic generators draw from a bounded template set the
    "validation" text was near-duplicate of training -- train loss 2.87 against val
    6.01 after 500 steps.  Any comparison built on that measures memorisation, not
    representation quality.  Generating the two corpora independently is the fix.
    """
    weights = weights or DOMAIN_WEIGHTS
    rng = random.Random(seed)
    target = int(target_mb * 1024 * 1024)
    english = Path(english_path).read_text(encoding="utf-8", errors="ignore")

    parts: Dict[str, List[str]] = {k: [] for k in weights}
    sizes: Dict[str, int] = {k: 0 for k in weights}
    budget = {k: int(target * w) for k, w in weights.items()}

    # English: contiguous slice, so it stays real prose
    need = min(budget["english"], len(english))
    off = min(english_offset, max(0, len(english) - need))
    parts["english"].append(english[off: off + need])
    sizes["english"] = len(parts["english"][0].encode())

    gens = {
        "hindi": lambda: _indic_sentence(rng, HINDI_STEMS, HINDI_SUFFIX, HINDI_VERBS, HINDI_FUNC),
        "kannada": lambda: _indic_sentence(rng, KANNADA_STEMS, KANNADA_SUFFIX, KANNADA_VERBS, KANNADA_FUNC),
        "tamil": lambda: _indic_sentence(rng, TAMIL_STEMS, TAMIL_SUFFIX, TAMIL_VERBS, TAMIL_FUNC),
        "code": lambda: _code_snippet(rng),
        "math": lambda: _math_snippet(rng),
    }
    for dom, gen in gens.items():
        while sizes[dom] < budget[dom]:
            s = gen()
            parts[dom].append(s)
            sizes[dom] += len(s.encode())

    # interleave in blocks so the model sees all domains throughout training
    blocks: List[str] = []
    streams = {k: "".join(v) for k, v in parts.items()}
    pos = {k: 0 for k in streams}
    BLK = 4000
    while any(pos[k] < len(streams[k]) for k in streams):
        for k in streams:
            if pos[k] < len(streams[k]):
                blocks.append(streams[k][pos[k]: pos[k] + BLK])
                pos[k] += BLK
    Path(out_path).write_text("".join(blocks), encoding="utf-8")
    return sizes


# ------------------------------------------------------- cross-domain probe sets
# Hand-built and small: diagnostic, not statistically strong.  Enough to catch a
# scheme that is actively broken (byte-position scores NEGATIVE separation on English
# and code), not enough to certify a 0.05 difference.
PROBE_PAIRS: Dict[str, Dict[str, List]] = {
    "English": {
        "relatives": [("run", "running"), ("teach", "teacher"), ("nation", "national"),
                      ("run", " run"), ("happy", "happiness"), ("connect", "connection")],
        "lookalikes": [("compute", "commute"), ("angel", "angle"), ("form", "from"),
                       ("dairy", "diary"), ("cat", "car"), ("quiet", "quite")],
    },
    "Hindi": {
        "relatives": [("पुस्तक", "पुस्तकें"), ("शिक्षक", "शिक्षा"), ("भारत", "भारतीय"),
                      ("विद्या", "विद्यालय"), ("मित्र", "मित्रों")],
        "lookalikes": [("कम", "काम"), ("दिन", "दीन"), ("मिल", "मील"),
                       ("पल", "पाल"), ("बल", "बाल")],
    },
    "Kannada/Tamil": {
        "relatives": [("ಪುಸ್ತಕ", "ಪುಸ್ತಕಗಳು"), ("புத்தகம்", "புத்தகங்கள்"),
                      ("ಶಾಲೆ", "ಶಾಲೆಯಲ್ಲಿ"), ("வீடு", "வீடுகள்")],
        "lookalikes": [("ಕಲ", "ಕಾಲ"), ("மலை", "மாலை"), ("ಮನ", "ಮಾನ")],
    },
    "Code": {
        "relatives": [("getValue", "setValue"), ("isEmpty", "isFull"),
                      ("MAX_SIZE", "MIN_SIZE"), ("addItem", "removeItem"),
                      ("HTTPServer", "HTTPClient"), ("user_name", "user_email")],
        "lookalikes": [("str", "std"), ("data", "date"), ("assert", "asset"),
                       ("Integer", "Iterator"), ("const", "count"), ("class", "clash")],
    },
    "Math/Sci": {
        "relatives": [("eigenvalue", "eigenvector"), ("mitochondria", "mitochondrial"),
                      ("differentiate", "differentiable"), ("hydrogen", "hydrogenate"),
                      ("symmetric", "symmetry")],
        "lookalikes": [("ion", "iron"), ("mole", "mold"), ("sine", "sink"),
                       ("\\int", "\\inf"), ("cosine", "cosign")],
    },
}
