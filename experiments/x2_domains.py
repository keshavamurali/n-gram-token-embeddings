"""
X2 -- Cross-domain behaviour: English, Indic, code, math/science.

Two questions.

**Structural.** ``d_p`` in the paper is a *byte* budget.  Indic scripts run 3 bytes
per character, so they get 3x coarser positional resolution than English, and some
ordinary words are truncated outright at the paper's production setting.  This is
invisible on English-only data.

**Behavioural.** Does the encoding rank *true relatives* above *look-alikes*?  We
score

    separation = mean cos(relatives) - mean cos(look-alikes)

A **negative** separation means the scheme thinks look-alikes are more related than
actual relatives -- which is what byte-position scores on English and on code.

Caveat, stated plainly: the probe pairs in ``ngfeat.corpus.PROBE_PAIRS`` are small and
hand-built.  They are diagnostic -- enough to catch a scheme that is actively broken,
not enough to certify a 0.05 difference.
"""

from __future__ import annotations

import json, math, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ngfeat.corpus import PROBE_PAIRS
from ngfeat.ngram import identifier_pieces, ngrams_of

ROOT = Path(__file__).resolve().parent.parent

SAMPLES = {
    "English": ["running", "teacher", "government", "international"],
    "Hindi": ["पुस्तक", "पुस्तकें", "शिक्षक", "भारतीय", "कर्नाटक"],
    "Kannada": ["ಪುಸ್ತಕ", "ಪುಸ್ತಕಗಳು", "ಬೆಂಗಳೂರು", "ನಮಸ್ಕಾರ"],
    "Tamil": ["புத்தகம்", "புத்தகங்கள்", "வணக்கம்", "தமிழ்"],
    "Code": ["getUserName", "get_user_name", "HTTPServer", "std::vector"],
    "Math/Sci": ["\\alpha", "\\begin{equation}", "H2SO4", "mitochondrial"],
}


def bytepos_set(w, pos_dim=32):
    return {(c, p) for p, c in enumerate(w.encode("utf-8", "surrogateescape")[:pos_dim])}


def cos(a, b):
    return len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0.0


def separation(featfn, pos, neg):
    p = [cos(featfn(a), featfn(b)) for a, b in pos]
    n = [cos(featfn(a), featfn(b)) for a, b in neg]
    return st.mean(p), st.mean(n), st.mean(p) - st.mean(n)


def main():
    print("=" * 78)
    print("X2-A  Bytes vs characters: the truncation problem the paper cannot see")
    print("=" * 78)
    print(f"\n  {'domain':<11}{'chars':>7}{'bytes':>7}{'B/char':>8}"
          f"{'chars in a 32-BYTE window':>28}")
    print("  " + "-" * 62)
    struct = []
    for dom, ws in SAMPLES.items():
        c = sum(len(w) for w in ws); b = sum(len(w.encode()) for w in ws)
        struct.append({"domain": dom, "chars": c, "bytes": b, "ratio": b / c,
                       "chars_in_32_bytes": 32 / (b / c)})
        print(f"  {dom:<11}{c:>7}{b:>7}{b/c:>8.2f}{32/(b/c):>27.1f}")

    print("\n  Words already truncated at the paper's production d_p = 32:")
    trunc = []
    for dom, ws in SAMPLES.items():
        for w in ws:
            nb = len(w.encode())
            if nb > 32:
                trunc.append({"domain": dom, "word": w, "chars": len(w), "bytes": nb})
                print(f"    {dom:<10}{w!r:<24}{len(w):>3} chars = {nb:>3} bytes")
    if not trunc:
        print("    (none in this small sample; Tamil plurals cross it at 11 chars)")

    print("\n" + "=" * 78)
    print("X2-B  Do the features rank relatives above look-alikes?")
    print("=" * 78)
    print("      (negative separation = the scheme has it BACKWARDS)\n")
    print(f"  {'domain':<15}{'scheme':<28}{'relatives':>10}{'lookalikes':>11}{'sep':>8}")
    print("  " + "-" * 72)
    beh = []
    schemes = [
        ("byte-position (paper)", lambda w: bytepos_set(w)),
        ("n-gram 2-3", lambda w: ngrams_of(w, 2, 3)),
        ("n-gram 3-6", lambda w: ngrams_of(w, 3, 6)),
        ("n-gram 3-6 + ident-split", lambda w: ngrams_of(w, 3, 6, split_identifiers=True)),
    ]
    for dom, pairs in PROBE_PAIRS.items():
        for i, (lab, fn) in enumerate(schemes):
            mp, mn, sep = separation(fn, pairs["relatives"], pairs["lookalikes"])
            beh.append({"domain": dom, "scheme": lab, "relatives": mp,
                        "lookalikes": mn, "separation": sep})
            print(f"  {dom if i==0 else '':<15}{lab:<28}{mp:>10.3f}{mn:>11.3f}{sep:>8.3f}")
        print()

    print("  Identifier splitting is what rescues code:")
    for w in ["getUserName", "MAX_SIZE", "HTTPServer", "std::vector"]:
        print(f"    {w:<14} -> {identifier_pieces(w)}")

    out = ROOT / "results" / "x2_domains.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"structural": struct, "truncated": trunc,
                               "behavioural": beh}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
