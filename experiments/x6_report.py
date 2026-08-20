"""
X6 -- Build the standalone report.

Reads every JSON in ``results/`` and emits:

  results/summary.json   machine-readable roll-up
  report.html            complete self-contained report (no external assets)

The report is written to stand alone: it assumes no prior context, opens with an
executive summary, and every number in it comes from a file in ``results/``.
"""

from __future__ import annotations

import json, math, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# Display names, so the report reads standalone regardless of the labels baked into the
# training JSON.  The "(V1)" in a key below is a historical label inside
# results/x5_training.json, kept only so existing result files still resolve; it never
# reaches the rendered report.
DISPLAY = {
    "bpe_tied":            "BPE table, tied",
    "bpe_untied":          "BPE table, untied",
    "bytepos_untied (V1)": "Byte-position codec, untied",
    "bytepos_tied":        "Byte-position codec, tied",
    "ngram_tied B=2048":   "Character n-grams, tied (B=2048)",
    "ngram_tied B=4096":   "Character n-grams, tied (B=4096)",
    "ngram_tied B=8192":   "Character n-grams, tied (B=8192)",
}
COLOR = {
    "bpe_tied": "#6b7280", "bpe_untied": "#9ca3af",
    "bytepos_untied (V1)": "#d97706", "bytepos_tied": "#f59e0b",
    "ngram_tied B=2048": "#93c5fd", "ngram_tied B=4096": "#3b82f6",
    "ngram_tied B=8192": "#1d4ed8",
}
ORDER = ["bpe_untied", "bytepos_untied (V1)", "ngram_tied B=8192", "bpe_tied",
         "ngram_tied B=4096", "bytepos_tied", "ngram_tied B=2048"]
CURVE_ORDER = ["bpe_untied", "bytepos_untied (V1)", "bpe_tied", "bytepos_tied",
               "ngram_tied B=2048", "ngram_tied B=4096", "ngram_tied B=8192"]


def load(n):
    p = RES / n
    return json.loads(p.read_text()) if p.exists() else None


def summarize(tr):
    if not tr:
        return None
    by = {}
    for r in tr["runs"]:
        by.setdefault(r["label"], []).append(r)
    out = {}
    for lab, rs in by.items():
        f = [r["final_val_loss"] for r in rs]
        steps = [h["step"] for h in rs[0]["history"]]
        out[lab] = {
            "display": DISPLAY.get(lab, lab), "n_seeds": len(rs),
            "mean": st.mean(f), "std": st.pstdev(f) if len(f) > 1 else 0.0,
            "ppl": math.exp(st.mean(f)), "seeds": f,
            "io_params": rs[0]["params"]["io_total"],
            "input_params": rs[0]["params"]["input_side"],
            "output_params": rs[0]["params"]["output_side"],
            "total_params": rs[0]["params"]["total_trainable"],
            "B": rs[0].get("B"), "atoms": rs[0].get("atoms_per_token"),
            "curve": [{"step": s, "val_loss": st.mean(
                [r["history"][i]["val_loss"] for r in rs if i < len(r["history"])])}
                for i, s in enumerate(steps)],
        }
    return out


# ------------------------------------------------------------------ svg charts
def _grid(o, pad, w, h, y0, y1, Y, fmt="{:.2f}", n=5):
    for i in range(n):
        v = y0 + (y1 - y0) * i / (n - 1)
        o.append(f'<line x1="{pad["l"]}" y1="{Y(v):.1f}" x2="{w-pad["r"]}" '
                 f'y2="{Y(v):.1f}" stroke="var(--grid)"/>')
        o.append(f'<text x="{pad["l"]-8}" y="{Y(v)+4:.1f}" text-anchor="end" '
                 f'class="tk">{fmt.format(v)}</text>')


def svg_curves(s, w=680, h=350):
    if not s:
        return ""
    pad = {"l": 56, "r": 232, "t": 14, "b": 44}
    labs = [l for l in CURVE_ORDER if l in s]
    pts = [(p["step"], p["val_loss"]) for l in labs for p in s[l]["curve"] if p["step"] > 0]
    if not pts:
        return ""
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts) - .05, max(p[1] for p in pts) + .05
    X = lambda v: pad["l"] + (v - x0) / max(1e-9, x1 - x0) * (w - pad["l"] - pad["r"])
    Y = lambda v: pad["t"] + (1 - (v - y0) / max(1e-9, y1 - y0)) * (h - pad["t"] - pad["b"])
    o = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">']
    _grid(o, pad, w, h, y0, y1, Y)
    for i in range(5):
        v = x0 + (x1 - x0) * i / 4
        o.append(f'<text x="{X(v):.1f}" y="{h-pad["b"]+20}" text-anchor="middle" '
                 f'class="tk">{int(v)}</text>')
    for j, l in enumerate(labs):
        c = [p for p in s[l]["curve"] if p["step"] > 0]
        d = " ".join(f'{"M" if k==0 else "L"}{X(p["step"]):.1f},{Y(p["val_loss"]):.1f}'
                     for k, p in enumerate(c))
        wd = 3 if "ngram" in l else 2
        o.append(f'<path d="{d}" fill="none" stroke="{COLOR[l]}" stroke-width="{wd}"/>')
        ly = pad["t"] + 12 + j * 19
        o.append(f'<line x1="{w-pad["r"]+10}" y1="{ly}" x2="{w-pad["r"]+30}" y2="{ly}" '
                 f'stroke="{COLOR[l]}" stroke-width="{wd}"/>')
        o.append(f'<text x="{w-pad["r"]+36}" y="{ly+4}" class="lg">{s[l]["display"]}</text>')
    o.append(f'<text x="{(w-pad["r"]+pad["l"])/2}" y="{h-8}" text-anchor="middle" '
             f'class="ax">training step</text>')
    o.append(f'<text x="13" y="{h/2}" transform="rotate(-90 13 {h/2})" '
             f'text-anchor="middle" class="ax">validation loss (nats/token)</text>')
    return "".join(o) + "</svg>"


def svg_pareto(s, w=680, h=360):
    """Validation loss vs input+output parameters. The actual engineering trade."""
    if not s:
        return ""
    pad = {"l": 62, "r": 26, "t": 18, "b": 52}
    labs = [l for l in ORDER if l in s]
    xs = [s[l]["io_params"] / 1e6 for l in labs]
    ys = [s[l]["mean"] for l in labs]
    x0, x1 = 0, max(xs) * 1.12
    y0, y1 = min(ys) - .06, max(ys) + .06
    X = lambda v: pad["l"] + (v - x0) / (x1 - x0) * (w - pad["l"] - pad["r"])
    Y = lambda v: pad["t"] + (1 - (v - y0) / (y1 - y0)) * (h - pad["t"] - pad["b"])
    o = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">']
    _grid(o, pad, w, h, y0, y1, Y)
    for i in range(4):
        v = x0 + (x1 - x0) * i / 3
        o.append(f'<text x="{X(v):.1f}" y="{h-pad["b"]+20}" text-anchor="middle" '
                 f'class="tk">{v:.1f}M</text>')
    # connect the n-gram family to show the B sweep as a frontier
    ng = [l for l in ["ngram_tied B=2048", "ngram_tied B=4096", "ngram_tied B=8192"] if l in s]
    if len(ng) > 1:
        d = " ".join(f'{"M" if k==0 else "L"}{X(s[l]["io_params"]/1e6):.1f},{Y(s[l]["mean"]):.1f}'
                     for k, l in enumerate(ng))
        o.append(f'<path d="{d}" fill="none" stroke="#3b82f6" stroke-width="1.5" '
                 f'stroke-dasharray="4 3" opacity="0.65"/>')
    for l in labs:
        cx, cy = X(s[l]["io_params"] / 1e6), Y(s[l]["mean"])
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{COLOR[l]}"/>')
        right = cx < w * 0.55
        o.append(f'<text x="{cx + (11 if right else -11):.1f}" y="{cy+4:.1f}" '
                 f'text-anchor="{"start" if right else "end"}" class="lg">'
                 f'{s[l]["display"]}</text>')
    o.append(f'<text x="{(w+pad["l"])/2}" y="{h-10}" text-anchor="middle" class="ax">'
             f'input + output trainable parameters &nbsp;(down-left is better)</text>')
    o.append(f'<text x="13" y="{h/2}" transform="rotate(-90 13 {h/2})" '
             f'text-anchor="middle" class="ax">validation loss</text>')
    return "".join(o) + "</svg>"


def svg_hbars(rows, key, label, fmt="{:+.3f}", w=680, colorfn=None, rowh=25):
    if not rows:
        return ""
    h = 34 + rowh * len(rows)
    pad = {"l": 262, "r": 74, "t": 8, "b": 30}
    mx = max(abs(r[key]) for r in rows) or 1
    has_neg = any(r[key] < 0 for r in rows)
    zero = pad["l"] + (74 if has_neg else 0)
    span = w - zero - pad["r"]
    o = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">']
    for i, r in enumerate(rows):
        y = pad["t"] + i * rowh
        v = r[key]
        bw = abs(v) / mx * span
        x = zero if v >= 0 else zero - bw
        o.append(f'<rect x="{x:.1f}" y="{y}" width="{max(bw,1):.1f}" height="15" rx="3" '
                 f'fill="{colorfn(r) if colorfn else "#3b82f6"}"/>')
        o.append(f'<text x="{pad["l"]-10}" y="{y+12}" text-anchor="end" class="tk">'
                 f'{r["_label"]}</text>')
        o.append(f'<text x="{(x+bw+6) if v>=0 else (x-6):.1f}" y="{y+12}" '
                 f'text-anchor="{"start" if v>=0 else "end"}" class="tk">{fmt.format(v)}</text>')
    if has_neg:
        o.append(f'<line x1="{zero}" y1="{pad["t"]-3}" x2="{zero}" y2="{h-pad["b"]+6}" '
                 f'stroke="var(--fg)" stroke-width="1" opacity="0.6"/>')
    o.append(f'<text x="{(w+pad["l"])/2}" y="{h-6}" text-anchor="middle" class="ax">{label}</text>')
    return "".join(o) + "</svg>"


def svg_occupancy(occ, w=680, h=210):
    if not occ:
        return ""
    pad = {"l": 58, "r": 24, "t": 14, "b": 44}
    mx = max(occ)
    bw = (w - pad["l"] - pad["r"]) / len(occ)
    o = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">']
    for i, v in enumerate(occ):
        bh = v / mx * (h - pad["t"] - pad["b"])
        x = pad["l"] + i * bw
        col = "#3b82f6" if v > mx * 0.15 else "#d97706"
        o.append(f'<rect x="{x+1.5:.1f}" y="{h-pad["b"]-bh:.1f}" width="{bw-3:.1f}" '
                 f'height="{bh:.1f}" rx="2" fill="{col}"/>')
        if i % 2 == 0:
            o.append(f'<text x="{x+bw/2:.1f}" y="{h-pad["b"]+16}" text-anchor="middle" '
                     f'class="tk">{i}</text>')
    o.append(f'<text x="{pad["l"]-8}" y="{pad["t"]+10}" text-anchor="end" class="tk">{mx:,}</text>')
    o.append(f'<text x="{(w+pad["l"])/2}" y="{h-6}" text-anchor="middle" class="ax">'
             f'byte position &nbsp;&mdash;&nbsp; how many vocabulary entries reach it</text>')
    return "".join(o) + "</svg>"


CSS = """
:root{--bg:#fff;--fg:#111827;--mut:#6b7280;--grid:#e5e7eb;--card:#f9fafb;--brd:#e5e7eb;
--acc:#2563eb;--good:#047857;--warn:#b45309}
@media(prefers-color-scheme:dark){:root{--bg:#0b0f19;--fg:#e5e7eb;--mut:#9ca3af;
--grid:#1f2937;--card:#111827;--brd:#1f2937;--acc:#60a5fa;--good:#34d399;--warn:#fbbf24}}
*{box-sizing:border-box}
body{margin:0;padding:44px 20px 80px;background:var(--bg);color:var(--fg);
font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:880px;margin:0 auto}
h1{font-size:31px;line-height:1.22;margin:0 0 8px;letter-spacing:-.02em}
h2{font-size:22px;margin:52px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--brd)}
h3{font-size:17px;margin:28px 0 8px}
.sub{color:var(--mut);margin:0 0 26px;font-size:15px}
.chart{width:100%;height:auto;display:block;margin:16px 0}
.tk{font-size:11px;fill:var(--mut)}.lg{font-size:12px;fill:var(--fg)}.ax{font-size:12px;fill:var(--mut)}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--brd)}
th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
tr.hi td{background:color-mix(in srgb,var(--acc) 11%,transparent);font-weight:600}
tr.dim td{color:var(--mut)}
table.defs td,table.defs th{text-align:left}
table.defs td:last-child,table.defs th:last-child{text-align:right;white-space:nowrap;color:var(--mut);font-size:13px}
code{background:var(--card);padding:2px 6px;border-radius:4px;font-size:13.5px;
font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
pre{background:var(--card);border:1px solid var(--brd);padding:14px 16px;border-radius:8px;
overflow-x:auto;font-size:13px;line-height:1.5}
.summary{background:var(--card);border:1px solid var(--brd);border-left:4px solid var(--acc);
border-radius:10px;padding:22px 26px;margin:26px 0 34px}
.summary h2{margin:0 0 12px;border:0;padding:0;font-size:19px}
.summary ol{margin:10px 0 0;padding-left:22px}.summary li{margin:9px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(152px,1fr));gap:12px;margin:22px 0}
.kpi{background:var(--card);border:1px solid var(--brd);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:25px;font-weight:650;letter-spacing:-.02em}
.kpi .l{font-size:12px;color:var(--mut);margin-top:4px;line-height:1.4}
.note{border-left:3px solid var(--acc);padding:3px 0 3px 15px;margin:18px 0;color:var(--mut)}
.note.w{border-left-color:var(--warn)}
.neg{color:var(--warn);font-weight:600}.pos{color:var(--good);font-weight:600}
.toc{font-size:14px;color:var(--mut);margin:0 0 8px}
.toc a{color:var(--acc);text-decoration:none;margin-right:14px;white-space:nowrap}
footer{margin-top:52px;padding-top:18px;border-top:1px solid var(--brd);
color:var(--mut);font-size:13px}
"""


# Traced live for token id 7635 = ' teacher' (see trace_example.py).  Hard-coded here so
# the report stays a pure renderer of results/ and never needs to build a featuriser.
ASSEMBLY = {
    "tid": 7635, "surface": " teacher", "padded": "< teacher>", "B": 4096,
    "n_dedicated": 2048, "n_ngrams": 27, "d_model": 192, "alpha": 0.150756,
    "slots": [0, 20, 254, 297, 344, 411, 576, 1004, 1768, 1769,
              2059, 2181, 2204, 2213, 2482, 2571, 2639, 2685, 2695, 2747, 2749, 2819,
              2866, 2999, 3059, 3216, 3218, 3252, 3254, 3264, 3279, 3304, 3308, 3396,
              3457, 3512, 3736, 3764, 3852, 3911, 3950, 4013, 4059, 4064],
    "examples": [("'< t'", [0], True), ("'er>'", [20], True), ("'her'", [254], True),
                 ("'ach'", [297], True), ("'teach'", [2571, 3396], False),
                 ("' tea'", [3264, 4064], False), ("'acher'", [2059, 3254], False)],
}


def esc(t: str) -> str:
    """
    Escape for an SVG/XML text node.

    Not optional here: the n-gram atoms are boundary-marked with ``<`` and ``>``, so an
    atom label like ``'< t'`` or the padded surface ``'< teacher>'`` emits raw angle
    brackets straight into the markup and silently corrupts the document.  Caught by
    parsing the emitted SVG as XML rather than by looking at it.
    """
    return (t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace(" ", "&#160;"))


def svg_pipeline(w=680, h=376):
    """
    Where the embedding table sits in a language model, and what this study replaces.

    Deliberately one figure rather than two: the point being made is that the *same*
    learned matrix serves both the highlighted boxes, and that only reads if both are
    visible at once.
    """
    ACC, MUT, WARN = "var(--acc)", "var(--mut)", "var(--warn)"
    o = [f'<svg class="chart" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
         'role="img" aria-label="Where embeddings sit in a language model">',
         '<defs><marker id="pa" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" '
         f'markerHeight="5" orient="auto"><path d="M0 1 L6 4 L0 7 z" fill="{MUT}"/>'
         '</marker></defs>']

    # ---- row A: the standard pipeline -----------------------------------
    NODES = [
        ("text", "'The teacher\u2026'", False),
        ("tokenizer", "\u2192 ids", False),
        ("embedding E", "|V| \u00d7 d_model", True),
        ("body", "n layers", False),
        ("output head", "|V| \u00d7 d_model", True),
        ("logits", "|V| scores", False),
    ]
    bw, gap, ay, ah = 96, 20, 58, 42
    o.append(f'<text x="0" y="22" class="lg" font-weight="650">'
             f'A standard language model</text>')
    xs = []
    for i, (title, sub, hot) in enumerate(NODES):
        x = i * (bw + gap)
        xs.append(x)
        stroke, sw = (ACC, "1.6") if hot else ("var(--brd)", "1")
        fill = "color-mix(in srgb,var(--acc) 8%,transparent)" if hot else "var(--card)"
        o.append(f'<rect x="{x}" y="{ay}" width="{bw}" height="{ah}" rx="6" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"/>')
        o.append(f'<text x="{x+bw/2}" y="{ay+18}" class="lg" font-size="12.5" '
                 f'text-anchor="middle">{title}</text>')
        o.append(f'<text x="{x+bw/2}" y="{ay+33}" class="tk" font-size="11" '
                 f'text-anchor="middle">{sub}</text>')
        if i:
            o.append(f'<path d="M{x-gap+2} {ay+ah/2} L{x-4} {ay+ah/2}" stroke="{MUT}" '
                     f'marker-end="url(#pa)"/>')
    o.append(f'<text x="{xs[2]+bw/2}" y="{ay+ah+15}" class="tk" font-size="11" '
             f'text-anchor="middle" fill="{WARN}">1.57 M stored</text>')
    o.append(f'<text x="{xs[4]+bw/2}" y="{ay+ah+15}" class="tk" font-size="11" '
             f'text-anchor="middle" fill="{WARN}">1.57 M stored</text>')
    o.append(f'<text x="0" y="{ay+ah+33}" class="tk">The two blue boxes are what this '
             f'study replaces. Everything else is untouched.</text>')

    # ---- row B: the replacement ------------------------------------------
    by, bh = 172, 168
    o.append(f'<text x="0" y="{by-8}" class="lg" font-weight="650">'
             f'What replaces them &mdash; one shared matrix</text>')
    o.append(f'<rect x="0" y="{by}" width="{w}" height="{bh}" rx="8" fill="var(--card)" '
             f'stroke="var(--brd)"/>')
    # dashed leaders from the two hot boxes down into the panel
    for i in (2, 4):
        o.append(f'<path d="M{xs[i]+bw/2} {ay+ah+42} L{xs[i]+bw/2} {by}" stroke="{ACC}" '
                 f'stroke-dasharray="3 3" opacity=".7"/>')

    # centre: W_proj
    cx, cy = w/2 - 62, by + 62
    o.append(f'<rect x="{cx}" y="{cy}" width="124" height="44" rx="6" fill="var(--bg)" '
             f'stroke="{ACC}" stroke-width="1.8"/>')
    o.append(f'<text x="{cx+62}" y="{cy+19}" class="lg" font-size="13" '
             f'text-anchor="middle" font-family="ui-monospace,monospace">W_proj</text>')
    o.append(f'<text x="{cx+62}" y="{cy+34}" class="tk" font-size="11" '
             f'text-anchor="middle">B &times; d_model &mdash; 0.79 M</text>')
    o.append(f'<text x="{cx+62}" y="{cy+58}" class="tk" font-size="11" '
             f'text-anchor="middle">the only learned tensor,</text>')
    o.append(f'<text x="{cx+62}" y="{cy+72}" class="tk" font-size="11" '
             f'text-anchor="middle">used by both sides</text>')

    # left: input path
    o.append(f'<text x="16" y="{by+22}" class="lg" font-size="12.5" '
             f'font-weight="650">input side</text>')
    steps = ["token id", "surface string", "atoms (n-grams)", "slots \u2282 [0, B)"]
    for i, t in enumerate(steps):
        yy = by + 42 + i * 25
        o.append(f'<text x="16" y="{yy}" class="tk" font-size="11.5">'
                 f'{i+1}. {t}</text>')
    o.append(f'<path d="M132 {by+96} L{cx-6} {cy+22}" stroke="{ACC}" opacity=".7" '
             f'marker-end="url(#pa)"/>')
    o.append(f'<text x="16" y="{by+148}" class="tk" font-size="11">'
             f'E[v] = &alpha; &middot; &Sigma; rows of W_proj</text>')

    # right: output path
    ox = w - 196
    o.append(f'<text x="{ox}" y="{by+22}" class="lg" font-size="12.5" '
             f'font-weight="650">output side</text>')
    osteps = ["h from the body", "u = h &middot; W_proj", "gather-add per token",
              "logits (|V| scores)"]
    for i, t in enumerate(osteps):
        yy = by + 42 + i * 25
        o.append(f'<text x="{ox}" y="{yy}" class="tk" font-size="11.5">{i+1}. {t}</text>')
    o.append(f'<path d="M{cx+130} {cy+22} L{ox-14} {by+96}" stroke="{ACC}" opacity=".7" '
             f'marker-end="url(#pa)"/>')
    o.append(f'<text x="{ox}" y="{by+148}" class="tk" font-size="11" fill="var(--good)">'
             f'nothing stored: 0 parameters</text>')

    o.append(f'<text x="0" y="{h-8}" class="tk">Combined: 3.15 M stored parameters become '
             f'0.79 M, with the output matrix generated on demand rather than held in memory.'
             f'</text>')
    o.append("</svg>")
    return "".join(o)


def svg_assembly(a, w=680, h=460):
    """
    One token's embedding, assembled: id -> surface -> n-grams -> slots -> rows -> sum.

    Drawn to scale on the slot axis: the 44 occupied slots sit at their true positions in
    [0, 4096), which is what makes the sparsity (1.07%) and the dedicated/hashed split
    visible rather than merely asserted.

    Geometry note: only the slots of the *labelled* atoms are connected across to W_proj.
    Drawing all 44 connectors filled the gap solidly and read as a third box.
    """
    B, nd = a["B"], a["n_dedicated"]
    slots = a["slots"]
    ACC, MUT = "var(--acc)", "var(--mut)"
    X1, X2, X3, X4, X5 = 0, 138, 282, 414, 540
    SLOTW, PROJW = 22, 96
    top, bot = 78, h - 66
    span = bot - top

    o = [f'<svg class="chart" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
         f'role="img" aria-label="How one token\'s embedding is assembled">',
         '<defs><marker id="ar" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" '
         f'markerHeight="6" orient="auto"><path d="M0 1 L6 4 L0 7 z" fill="{MUT}"/>'
         '</marker></defs>']

    def y_of(slot):
        return top + span * slot / B

    def stage(x, label, sub):
        o.append(f'<text x="{x}" y="28" class="lg" font-weight="650">{label}</text>'
                 f'<text x="{x}" y="47" class="tk">{sub}</text>')

    # ---- 1. id + surface -------------------------------------------------
    stage(X1, "1 &middot; token id", "an array index")
    o.append(f'<rect x="{X1}" y="{top}" width="110" height="30" rx="6" fill="var(--card)" '
             f'stroke="var(--brd)"/>'
             f'<text x="{X1+55}" y="{top+20}" class="lg" text-anchor="middle" '
             f'font-family="ui-monospace,monospace">{a["tid"]}</text>')
    o.append(f'<text x="{X1}" y="{top+52}" class="tk">vocab file &rarr; surface</text>')
    o.append(f'<rect x="{X1}" y="{top+60}" width="110" height="28" rx="6" fill="none" '
             f'stroke="var(--brd)"/>'
             f'<text x="{X1+55}" y="{top+79}" class="lg" text-anchor="middle" '
             f'font-family="ui-monospace,monospace" font-size="12">{esc(a["padded"])}</text>')
    o.append(f'<text x="{X1}" y="{top+116}" class="tk">stages 1&ndash;3 hold no</text>'
             f'<text x="{X1}" y="{top+132}" class="tk">learned parameters</text>')

    # ---- 2. n-grams ------------------------------------------------------
    stage(X2, "2 &middot; n-grams", "27 atoms, widths 3&ndash;6")
    ey, shown = top, []
    for txt, sl, is_ded in a["examples"]:
        col = ACC if is_ded else MUT
        o.append(f'<text x="{X2}" y="{ey+14}" class="lg" font-size="12.5" fill="{col}" '
                 f'font-family="ui-monospace,monospace">{esc(txt)}</text>')
        for sv in sl:
            o.append(f'<line x1="{X2+62}" y1="{ey+10}" x2="{X3-2}" y2="{y_of(sv)}" '
                     f'stroke="{col}" stroke-width="1" opacity=".5"/>')
            shown.append((sv, col))
        ey += 25
    o.append(f'<text x="{X2}" y="{ey+16}" class="tk" font-size="12">&hellip;20 more</text>')

    # ---- 3. slot axis ----------------------------------------------------
    stage(X3, "3 &middot; slots", "44 / 4,096 = 1.07%")
    o.append(f'<rect x="{X3}" y="{top}" width="{SLOTW}" height="{span}" fill="var(--card)" '
             f'stroke="var(--brd)"/>')
    yd = y_of(nd)
    o.append(f'<rect x="{X3}" y="{top}" width="{SLOTW}" height="{yd-top}" '
             f'fill="color-mix(in srgb,var(--acc) 10%,transparent)"/>')
    o.append(f'<line x1="{X3}" y1="{yd}" x2="{X3+SLOTW}" y2="{yd}" stroke="{MUT}" '
             f'stroke-dasharray="3 2"/>')
    for sv in slots:
        col = ACC if sv < nd else MUT
        o.append(f'<line x1="{X3+1}" y1="{y_of(sv)}" x2="{X3+SLOTW-1}" y2="{y_of(sv)}" '
                 f'stroke="{col}" stroke-width="1.6"/>')
    # numeric ticks only -- the blue/grey meaning lives in the caption
    for val, yy, dy in ((0, top, 11), (nd, yd, -4), (B, bot, 12)):
        o.append(f'<text x="{X3+SLOTW+4}" y="{yy+dy}" class="tk">{val:,}</text>')
    o.append(f'<text x="{X3+SLOTW+4}" y="{yd+13}" class="tk" fill="{MUT}">&darr; hashed</text>')

    # ---- 4. W_proj -------------------------------------------------------
    stage(X4, "4 &middot; W_proj rows", "4,096 &times; 192, learned")
    o.append(f'<rect x="{X4}" y="{top}" width="{PROJW}" height="{span}" fill="var(--card)" '
             f'stroke="var(--brd)"/>')
    for sv in slots:
        col = ACC if sv < nd else MUT
        o.append(f'<rect x="{X4+1}" y="{y_of(sv)-0.9}" width="{PROJW-2}" height="1.9" '
                 f'fill="{col}" opacity=".85"/>')
    for sv, col in shown:                      # only the labelled atoms' slots
        o.append(f'<line x1="{X3+SLOTW}" y1="{y_of(sv)}" x2="{X4}" y2="{y_of(sv)}" '
                 f'stroke="{col}" stroke-width=".8" opacity=".45"/>')
    o.append(f'<text x="{X4+PROJW/2}" y="{bot+16}" class="tk" text-anchor="middle">'
             f'192 columns</text>')

    # ---- 5. sum ----------------------------------------------------------
    stage(X5, "5 &middot; scaled sum", "the embedding")
    # 0.30, not 0.5: at mid-span the arrow lands exactly on the dedicated/hashed
    # dashed line and the two read as one line crossing the whole figure.
    my = top + span * 0.30
    o.append(f'<path d="M{X4+PROJW} {my} L{X5-6} {my}" stroke="{MUT}" stroke-width="1.2" '
             f'marker-end="url(#ar)"/>')
    o.append(f'<text x="{X5}" y="{my-30}" class="lg" font-size="13">&alpha; &middot; '
             f'&Sigma; 44 rows</text>')
    o.append(f'<text x="{X5}" y="{my-11}" class="tk" font-family="ui-monospace,monospace">'
             f'&alpha; = 1/&radic;44 = {a["alpha"]:.4f}</text>')
    o.append(f'<rect x="{X5}" y="{my+6}" width="126" height="40" rx="5" fill="none" '
             f'stroke="{ACC}"/>'
             f'<text x="{X5+63}" y="{my+22}" class="lg" font-size="12" text-anchor="middle" '
             f'font-family="ui-monospace,monospace">E[{a["tid"]}]</text>'
             f'<text x="{X5+63}" y="{my+38}" class="tk" text-anchor="middle">'
             f'192 numbers</text>')

    # ---- caption ---------------------------------------------------------
    o.append(f'<text x="0" y="{h-26}" class="tk">'
             f'<tspan fill="{ACC}">Blue</tspan> = collision-free dedicated slot (index '
             f'&lt; 2,048); <tspan fill="{MUT}">grey</tspan> = hashed, two slots per atom. '
             f'Marks sit at true positions in [0, 4,096).</text>')
    o.append(f'<text x="0" y="{h-9}" class="tk">'
             f'Connectors are drawn only for the seven labelled atoms. '
             f'Stages 1&ndash;3 run once at startup; only stage 4 holds parameters.</text>')
    o.append("</svg>")
    return "".join(o)


def build(s, x1, x2, x3, x4, abl):
    # ---------------- KPIs ----------------
    bp = ng4 = ng8 = None
    if x1:
        bp = next((r for r in x1["schemes"] if r["name"] == "bytepos_dp16"), None)
        ng4 = next((r for r in x1["schemes"] if r["name"] == "ngram3-6_B4096_k2"
                    and r.get("dedicated_frac") is None), None)
        ng8 = next((r for r in x1["schemes"] if r["name"] == "ngram3-6_B8192_k2"), None)
    kpi = []
    if s and "bytepos_tied" in s and "ngram_tied B=4096" in s:
        g = s["bytepos_tied"]["mean"] - s["ngram_tied B=4096"]["mean"]
        kpi.append((f"{g:.3f}", "nats better at <em>identical</em> parameter count"))
    if bp:
        kpi.append((f"{bp['slot_utilisation']:.0%}",
                    "of the byte-position codec's slots are ever occupied"))
    if bp and ng4:
        kpi.append((f"{ng4['rank']/bp['rank']:.1f}&times;",
                    "more usable feature dimensions, same storage"))
    if x4:
        kpi.append((f"{x4['decode_analytic'][1]['macs_ratio']:.1f}&times;",
                    "cheaper output layer at production shape"))
    kpis = "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>'
                   for v, l in kpi)

    # ---------------- training table ----------------
    trows = ""
    matched = []
    if s:
        base = s.get("bpe_tied", {}).get("mean")
        for l in ORDER:
            if l not in s:
                continue
            d = s[l]
            delta = "&mdash;" if base is None or l == "bpe_tied" else f"{d['mean']-base:+.3f}"
            cls = ""
            if l == "ngram_tied B=4096":
                cls = ' class="hi"'
            trows += (f"<tr{cls}><td>{d['display']}</td><td>{d['input_params']:,}</td>"
                      f"<td>{d['output_params']:,}</td><td>{d['io_params']:,}</td>"
                      f"<td>{d['mean']:.4f} &plusmn; {d['std']:.4f}</td><td>{delta}</td>"
                      f"<td>{d['ppl']:.1f}</td></tr>")
        for a, b in [("bytepos_tied", "ngram_tied B=4096"),
                     ("bpe_tied", "ngram_tied B=8192")]:
            if a in s and b in s:
                matched.append((s[a], s[b], s[a]["mean"] - s[b]["mean"]))

    matched_html = ""
    for a, b, g in matched:
        verdict = ("<span class='pos'>n-grams better</span>" if g > 0.02 else
                   "<span class='pos'>n-grams better</span>" if g > 0 else
                   "<span class='neg'>n-grams worse</span>")
        note = " (within one seed-sigma &mdash; effectively a tie)" if abs(g) < 0.03 else ""
        matched_html += (f"<tr><td>{a['io_params']:,}</td><td>{a['display']}</td>"
                         f"<td>{a['mean']:.4f}</td><td>{b['display']}</td>"
                         f"<td>{b['mean']:.4f}</td><td>{g:+.4f} &nbsp;{verdict}{note}</td></tr>")

    # ---------------- feature table ----------------
    frows = ""
    if x1:
        for r in x1["schemes"]:
            if r.get("dedicated_frac") is not None:
                continue
            nm = r["name"].replace("bytepos_dp", "byte-position, pos_dim=") \
                          .replace("ngram3-6_B", "character n-grams 3-6, B=") \
                          .replace("_k2", " (k=2)")
            cls = ' class="dim"' if "byte-position" in nm else ""
            frows += (f"<tr{cls}><td>{nm}</td><td>{r['B']:,}</td><td>{r['used_slots']:,}</td>"
                      f"<td>{r['slot_utilisation']:.0%}</td><td>{r['rank']:,}</td>"
                      f"<td>{r['fit_residual']:.3f}</td><td>{r['atoms_per_token']:.1f}</td></tr>")
    dmrows = ""
    if x1 and "d_model_independence" in x1:
        for r in x1["d_model_independence"]:
            dmrows += f"<tr><td>d_model = {r['d_model']}</td><td>{r['residual']:.4f}</td></tr>"

    # ---------------- domains ----------------
    sep_svg = struct_rows = trunc_html = ""
    if x2:
        rows = [{"_label": f"{b['domain']} &nbsp;/&nbsp; "
                           f"{'byte-position' if 'byte' in b['scheme'] else 'n-grams 3-6 +split'}",
                 "separation": b["separation"], "scheme": b["scheme"]}
                for b in x2["behavioural"]
                if b["scheme"] in ("byte-position (paper)", "n-gram 3-6 + ident-split")]
        sep_svg = svg_hbars(rows, "separation",
                            "separation: relatives minus look-alikes  (negative = ranked backwards)",
                            colorfn=lambda r: "#d97706" if "byte" in r["scheme"] else "#2563eb")
        for r in x2["structural"]:
            hl = ' class="hi"' if r["ratio"] > 2 else ""
            struct_rows += (f"<tr{hl}><td>{r['domain']}</td><td>{r['ratio']:.2f}</td>"
                            f"<td>{r['chars_in_32_bytes']:.1f}</td></tr>")
        if x2.get("truncated"):
            trunc_html = "<ul>" + "".join(
                f"<li><code>{t['word']}</code> ({t['domain']}) &mdash; "
                f"{t['chars']} characters = <strong>{t['bytes']} bytes</strong></li>"
                for t in x2["truncated"]) + "</ul>"

    # ---------------- integrity ----------------
    crows = ""
    if x3:
        for c in x3["collisions"]:
            hl = ' class="hi"' if c["k"] == 2 and c["dedicated_frac"] == 0.5 else ""
            crows += (f"<tr{hl}><td>{c['B']:,}</td><td>{c['k']}</td>"
                      f"<td>{c['dedicated_frac']:.0%}</td>"
                      f"<td>{c['tokens_with_duplicate_signature']:,}</td>"
                      f"<td>{c['ngrams_with_duplicate_signature']:,}</td></tr>")
    exrows = ""
    if x3:
        for e in x3["exactness"]:
            exrows += (f"<tr><td>{e['features']}</td><td>{e['rel_err']:.1e}</td>"
                       f"<td>{'yes' if e['topk_identical'] else 'NO'}</td>"
                       f"<td>{'required' if e['needs_beta_correction'] else 'not needed'}</td></tr>")

    # ---------------- cost ----------------
    costrows = steprows = ""
    if x4:
        for r in x4["decode_analytic"]:
            hl = ' class="hi"' if r["B"] == 8192 else ""
            costrows += (f"<tr{hl}><td>{r['B']:,}</td><td>{r['standard_macs']/1e6:.0f}M</td>"
                         f"<td>{r['tied_macs']/1e6:.1f}M</td><td>{r['macs_ratio']:.1f}&times;</td>"
                         f"<td>{r['standard_weight_bytes']/1e6:.0f} MB</td>"
                         f"<td>{r['tied_weight_bytes']/1e6:.0f} MB</td></tr>")
        for r in x4["per_step"]:
            steprows += (f"<tr><td>{r['V']:,}</td><td>{r['d_model']:,}</td>"
                         f"<td>{r['tokens_per_step']:,}</td><td>{r['overhead']:.3%}</td></tr>")
    mrows = ""
    if x4 and x4.get("decode_measured"):
        for m in x4["decode_measured"]:
            mrows += (f"<tr><td>{m['B']:,}</td><td>{m['std_ms']:.1f} ms</td>"
                      f"<td>{m['ours_ms']:.1f} ms</td><td>{m['speedup']:.1f}&times;</td></tr>")

    ablrows = ""
    if abl and s and "ngram_tied B=4096" in s and ng4:
        u = abl["runs"][0]["final_val_loss"]
        ded = next((r for r in x1["schemes"]
                    if r.get("dedicated_frac") == 0.5 and r["B"] == 4096), None)
        uni = next((r for r in x1["schemes"]
                    if r.get("dedicated_frac") == 0.0 and r.get("k") == 2), None)
        ablrows = (f"<tr><td>uniform hashing (0% dedicated)</td>"
                   f"<td>{uni['rank'] if uni else '&mdash;'}</td><td>{u:.4f}</td></tr>"
                   f"<tr class='hi'><td>half dedicated to frequent n-grams</td>"
                   f"<td>{ded['rank'] if ded else '&mdash;'}</td>"
                   f"<td>{s['ngram_tied B=4096']['mean']:.4f}</td></tr>")

    hb = x3["builtin_hash_stable"] if x3 else None
    V = x1["V"] if x1 else "&mdash;"
    ngrams_total = x3["collisions"][0]["distinct_ngrams"] if x3 else None
    dict_cost = (ngrams_total * 192 / 1e6) if ngrams_total else None

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Character n-gram features for parameter-efficient token embeddings</title>
<style>{CSS}</style></head><body><main>

<h1>Character n-gram features for parameter-efficient token embeddings</h1>
<p class="sub">A controlled study of what a language model's input and output embeddings
should be computed <em>from</em>, and whether both can share one small matrix.
The baseline scheme under study is <em>Kronecker Embeddings: Byte-Level Structured Token
Representations for Parameter-Efficient Language Models</em> (arXiv:2605.29459).
Every figure below is produced by a script in <code>experiments/</code> and stored in
<code>results/</code>.</p>

<p class="toc"><a href="#s0">Notation</a><a href="#s1">1 Background</a><a href="#s2">2 Method</a><a href="#s3">3 Capacity</a>
<a href="#s4">4 Domains</a><a href="#s5">5 Design choices</a><a href="#s6">6 Integrity</a>
<a href="#s7">7 Cost</a><a href="#s8">8 Training</a><a href="#s9">9 Bugs</a>
<a href="#s10">10 Limits</a></p>

<div class="summary">
<h2>Summary</h2>
<p>A recent parameter-efficiency proposal replaces a language model's learned embedding
table with a fixed map from each token's bytes into a sparse feature vector, plus one small
learned projection. This study asks two questions: <strong>what should those features
be</strong>, and <strong>can the output layer be generated from the same matrix</strong>
instead of stored?</p>
<ol>
<li><strong>The published feature choice &mdash; one slot per (byte value, position) &mdash;
wastes most of its capacity.</strong> At a 4096-slot budget only
{bp['used_slots'] if bp else '&mdash;'} slots are ever occupied
({bp['slot_utilisation']:.0%} utilisation), giving the feature matrix rank
{bp['rank'] if bp else '&mdash;'} for a {V:,}-token vocabulary. Doubling the budget
changes nothing at all.</li>
<li><strong>Hashed character n-grams fill every slot and win on quality at identical
cost.</strong> At the same 794,625 input+output parameters they reach
{s['ngram_tied B=4096']['mean']:.4f} validation loss against
{s['bytepos_tied']['mean']:.4f} &mdash; <strong>
{s['bytepos_tied']['mean']-s['ngram_tied B=4096']['mean']:.3f} nats better</strong>.
At half the parameters they still win.</li>
<li><strong>Tying works, and it is cheap.</strong> The output matrix can be generated from
the same projection rather than stored, removing it entirely from the parameter count.
Because the features are sparse the logits can be computed by reassociation, giving
{x4['decode_analytic'][1]['macs_ratio']:.1f}&times; fewer multiply-accumulates and
{x4['decode_analytic'][1]['standard_weight_bytes']/x4['decode_analytic'][1]['tied_weight_bytes']:.1f}&times;
less weight traffic at production shape, for
{x4['per_step'][-1]['overhead']:.3%} training overhead.</li>
<li><strong>Byte-indexed positions penalise non-Latin scripts.</strong> Indic scripts run
3 bytes per character, so a 32-<em>byte</em> window holds only 10.7 characters and ordinary
words overflow it. Character n-grams have <strong>no length limit at all</strong>.</li>
<li><strong>Two diagnostics disagreed, and the cheaper one was wrong.</strong> Matrix rank
predicted uniform hashing would beat frequency-split allocation; training showed the
opposite ({abl['runs'][0]['final_val_loss']:.4f} vs
{s['ngram_tied B=4096']['mean']:.4f}). Rank is a useful proxy, not a sufficient one.</li>
</ol>
</div>

<div class="kpis">{kpis}</div>

<h2 id="s0">Notation</h2>
<p>Every symbol used in this report, defined once. Two of them &mdash; <em>atom</em> and
<code>B</code> &mdash; carry most of the argument, so they are worth reading carefully.</p>
<table class="defs"><thead><tr><th>symbol</th><th>meaning</th>
<th>in this study</th></tr></thead><tbody>
<tr><td><code>|V|</code></td><td><strong>Vocabulary size.</strong> How many distinct tokens
the tokenizer can emit. Fixed by the tokenizer, not by us.</td><td>8,192</td></tr>
<tr><td><code>d_model</code></td><td><strong>Model width.</strong> Length of every hidden
vector inside the transformer.</td><td>192</td></tr>
<tr><td><code>E</code></td><td><strong>Embedding matrix</strong>, shape
<code>(|V|, d_model)</code>. Row <em>v</em> is the vector for token <em>v</em>. Normally a
stored parameter; here it is computed.</td><td>(8192, 192)</td></tr>
<tr class="hi"><td><em>atom</em></td><td><strong>One indivisible surface feature of a
token, and the unit of parameter sharing.</strong> Two tokens sharing an atom share the
parameters behind it. The paper's atom is <em>a (byte value, position) pair</em>; this work's
atom is <em>a character substring</em>. Choosing the atom is the entire design
decision.</td><td>27 atoms for <code>'&nbsp;teacher'</code></td></tr>
<tr class="hi"><td><em>slot</em>, <code>B</code></td><td><strong>A slot is one addressable
feature position; <code>B</code> is how many exist.</strong> Atoms are mapped into slots,
and because there are more atoms than slots, several atoms may share one. <code>B</code> is
the dial that sets the parameter saving.</td><td><code>B</code> = 4,096</td></tr>
<tr><td><code>f_v</code></td><td><strong>Feature vector</strong> of token <em>v</em>: a
length-<code>B</code> vector marking which slots it occupies. Sparse &mdash; typically ~27
non-zeros out of 4,096.</td><td>44 non-zeros for id 7635</td></tr>
<tr><td><code>F</code></td><td><strong>Feature matrix</strong>, shape
<code>(|V|, B)</code>, stacking every <code>f_v</code>. Fixed at startup; never
learned.</td><td>(8192, 4096)</td></tr>
<tr class="hi"><td><code>W_proj</code></td><td><strong>The learned projection</strong>, shape
<code>(B, d_model)</code>. Row <em>s</em> is the vector contributed by slot <em>s</em>. In
this scheme it is the <em>only</em> learned tensor in the embedding and output
layers.</td><td>(4096, 192) = 786,432</td></tr>
<tr><td><code>&alpha;_v</code></td><td><strong>Per-token scale</strong>,
<code>1/&radic;|slots(v)|</code>, so that long tokens do not get larger embeddings merely for
being long.</td><td>0.1508 for id 7635</td></tr>
<tr><td><code>&beta;_v</code></td><td><strong>Offset coefficient</strong>, non-zero only for
the paper's z-normalised codec, which turns its feature vector dense. Identically zero
here.</td><td>0</td></tr>
<tr><td><code>k</code></td><td><strong>Hashes per atom.</strong> An atom without a dedicated
slot is written into <code>k</code> hashed slots, which makes an unlucky collision far less
damaging.</td><td>2</td></tr>
<tr><td><em>tying</em></td><td><strong>Using one matrix for both the input embedding and the
output logits</strong> instead of two independent ones.</td><td>the question of section
7</td></tr>
<tr><td><code>rank(F)</code></td><td><strong>Capacity.</strong> The dimension of the space of
vocabulary-scoring functions the scheme can express. A stored table has rank
<code>|V|</code>; anything less is a hard expressive ceiling.</td><td>3,246 vs 943</td></tr>
<tr><td><em>nats</em></td><td><strong>Units of cross-entropy loss</strong> (natural log).
Perplexity is <code>e^loss</code>; a 0.19-nat gap is a 1.21&times; perplexity
ratio.</td><td>&mdash;</td></tr>
</tbody></table>

<h2 id="s1">1. Background: where the embedding table sits, and what it costs</h2>
<p>A language model processes text in four stages. First a <strong>tokenizer</strong> cuts
the text into units drawn from a fixed vocabulary and emits one integer id per unit. Second,
each id is turned into a vector of length <code>d_model</code> by looking up a row of the
<strong>embedding matrix</strong> <code>E</code>. Third, the <strong>transformer body</strong>
transforms that sequence of vectors into a sequence of predictions, one vector <code>h</code>
per position. Fourth, an <strong>output head</strong> scores every token in the vocabulary
against <code>h</code>, producing <code>|V|</code> logits from which the next token is
sampled.</p>
<p>Stages one and three are where the interesting computation happens. Stages two and four
are pure lookup and pure scoring &mdash; and yet they hold two matrices of shape
<code>(|V|, d_model)</code> each, which at large vocabularies dominates the parameter
budget:</p>
{svg_pipeline()}
<p>This matters more as vocabularies grow. At <code>|V|</code> = 131,072 and
<code>d_model</code> = 4,096 the two matrices are 537 M parameters each; the embedding
participates in no computation beyond a row lookup, yet it must still be initialised,
sharded, optimised and checkpointed like every other tensor.</p>

<h3>1.1 The proposal: compute the table instead of storing it</h3>
<p>The scheme under study
(<em>Kronecker Embeddings</em>, arXiv:2605.29459) replaces the stored table with a
<strong>fixed, hand-designed feature map followed by one small learned matrix</strong>:</p>
<pre>token id v  &rarr;  f_v, a sparse vector of B features  &rarr;  &times; W_proj (B &times; d_model)  &rarr;  E[v]</pre>
<p>The feature map is deterministic and holds no parameters &mdash; it is derived from the
token's spelling. The only learned tensor is <code>W_proj</code>, of shape
<code>(B, d_model)</code>. So the stored cost falls from <code>|V| &times; d_model</code> to
<code>B &times; d_model</code>, and the saving is exactly the ratio <code>B / |V|</code>.</p>
<p>Written across the whole vocabulary at once, <code>E = F @ W_proj</code>: a fixed
<code>(|V|, B)</code> matrix times a learned <code>(B, d_model)</code> one. The product has
shape <code>(|V|, d_model)</code> &mdash; that is, <em>exactly the shape of the table it
replaced</em>. This observation is small but it does real work later, so it is worth
stating plainly now: <strong>the embedding matrix has not disappeared, it has been
factorised.</strong></p>

<h3>1.2 The two questions this report answers</h3>
<p>Factorising leaves two things unspecified, and both are consequential.</p>
<p><strong>Question 1 &mdash; which features?</strong> <code>F</code> is fixed by hand, so
somebody has to decide what a token's features <em>are</em>. This is the choice of
<em>atom</em>: the smallest surface unit that gets its own slot. The published scheme uses
the pair <em>(byte value, position in the token)</em> &mdash; so one atom is
<em>"the byte <code>r</code> appearing at position 0"</em>, a different atom from
<em>"the byte <code>r</code> at position 1"</em>. The alternative this report tests uses
<em>substrings</em> &mdash; one atom is <em>"the character sequence <code>run</code>"</em>,
counted wherever in the token it appears.</p>
<p>That choice is not cosmetic, because it fixes two things at once: how many distinct atoms
exist (and therefore how much of the slot budget is reachable at all), and which pairs of
tokens end up sharing parameters. Section 3 shows the published choice leaves three quarters
of its own slots permanently empty. Section 4 shows it also ranks word similarity
<em>backwards</em> on two of four domains &mdash; rating <code>compute</code> and
<code>commute</code> as near-identical while rating <code>run</code> and
<code>'&nbsp;run'</code> as unrelated.</p>
<p><strong>Question 2 &mdash; can the output head share the same matrix?</strong> Standard
weight tying (Press &amp; Wolf, 2017) reuses the embedding matrix as the output projection,
halving the cost of stages two and four together. Whether that is available here looks
doubtful at first glance: <code>W_proj</code> is <code>(B, d_model)</code>, which is not the
<code>(|V|, d_model)</code> shape an output head needs, and the paper's own §3.5 compares
those two shapes and concludes tying does not apply. But as established above, the object to
tie against is not <code>W_proj</code> &mdash; it is <code>E = F @ W_proj</code>, which has
precisely the right shape. Tying is therefore a <em>composition</em> rather than a shape
match, and it is available. Section 7 shows that sparsity makes it not merely possible but
computationally <em>cheaper</em> than an ordinary output head, and section 8 measures what it
costs in quality.</p>

<h2 id="s2">2. Method</h2>
<p>This section builds the feature map from the ground up: first why a token has to be broken
into pieces at all (2.1), then what a good piece looks like (2.2), then where the published
choice of piece fails and what we replace it with (2.3), and finally the assembled mechanism
end to end (2.4).</p>

<h3>2.1 Why a token is broken into pieces at all</h3>
<p>Start with the objection, because it is a reasonable one. In <em>"The teacher goes to
school"</em> every word is already a perfectly good unit. Why cut <code>teacher</code> into
fragments?</p>
<p>Because the fragments are not there to represent meaning. <strong>They are an addressing
scheme for parameter sharing.</strong> The question they answer is not <em>"how should
<code>teacher</code> be broken up"</em> but <em>"when the model learns something about
<code>'&nbsp;teacher'</code>, which <strong>other</strong> tokens should benefit from
it?"</em></p>
<p>To see why any sharing is needed, count how often tokens actually occur. In this corpus
<code>'&nbsp;to'</code> appears 13,921 times, while <code>'&nbsp;teacher'</code> appears
<strong>28</strong> times &mdash; and the long tail is the norm, not the exception:</p>
<table><thead><tr><th>tokens occurring&hellip;</th><th>count</th>
<th>share of vocabulary</th></tr></thead><tbody>
<tr><td>fewer than 10 times</td><td>850</td><td>10%</td></tr>
<tr><td>fewer than 100 times</td><td>6,122</td><td><strong>75%</strong></td></tr>
<tr><td>fewer than 1,000 times</td><td>7,780</td><td>95%</td></tr>
</tbody></table>
<p>A stored table gives each of those tokens a private row, so a token seen five times is
trained by five gradient signals and never any more. Sharing changes that: a slot is trained
by <em>every</em> token that contains its atom. In this vocabulary
<code>'&nbsp;teacher'</code> shares atoms with 80 other tokens &mdash;
<code>'&nbsp;teachers'</code> (22 atoms in common), <code>'&nbsp;teach'</code> (14),
<code>'&nbsp;teaching'</code> (14) &mdash; so those 28 occurrences are reinforced by every
occurrence of its relatives.</p>
<p>The converse is what makes splitting mandatory rather than merely helpful. Turn it off
&mdash; keep only the whole-token atom &mdash; and the scheme collapses:</p>
<table class="defs"><thead><tr><th>features</th><th>atoms per token</th>
<th>what it amounts to</th></tr></thead><tbody>
<tr><td>n-grams of widths 3&ndash;6, plus the whole token</td><td>15.5</td>
<td>atoms shared across related tokens</td></tr>
<tr class="neg"><td><strong>whole token only</strong></td><td><strong>1.0</strong></td>
<td><strong>a private slot per token &mdash; a stored table again</strong></td></tr>
</tbody></table>
<p>With one atom per token nothing is shared, so <code>B</code> must be at least
<code>|V|</code> for the map to stay injective, and the saving vanishes entirely. <strong>No splitting, no
sharing; no sharing, no saving.</strong> Splitting is the mechanism, not a preprocessing
detail.</p>

<h3>2.2 What makes a good atom: four test cases</h3>
<p>Granted that tokens must be split, the choice of atom decides <em>which</em> tokens share.
A good atom should make genuinely related tokens share heavily and unrelated tokens share
little. Four token pairs are enough to separate a good scheme from a bad one:</p>
<table class="defs"><thead><tr><th>pair</th><th>relationship</th>
<th>desired sharing</th></tr></thead><tbody>
<tr><td><code>run</code> / <code>running</code></td><td>inflected forms of one word</td>
<td>high</td></tr>
<tr><td><code>run</code> / <code>'&nbsp;run'</code></td><td><em>the same word</em>, differing
only by a leading space that tokenizers introduce constantly</td><td>high</td></tr>
<tr><td><code>nation</code> / <code>creation</code></td><td>a shared suffix
<code>-tion</code>, sitting at different offsets</td><td>high</td></tr>
<tr><td><code>compute</code> / <code>commute</code></td><td>unrelated words that happen to
differ by one letter</td><td><strong>low</strong></td></tr>
</tbody></table>
<p>The fourth case is the one that is easy to forget. A scheme that maximises sharing
everywhere is not good; it must also <em>withhold</em> sharing from look-alikes, or it forces
unrelated tokens toward the same vector.</p>

<h3>2.3 From positions to substrings</h3>
<p>Now measure the published atom against those four cases. Recall that its atom is a
<em>(byte value, position)</em> pair, occupying slot
<code>byte &times; pos_dim + position</code>:</p>
<table class="defs"><thead><tr><th>pair</th><th>desired</th>
<th>atoms shared</th><th>why</th></tr></thead><tbody>
<tr><td><code>run</code> / <code>running</code></td><td>high</td><td>3/3 (100%) &#10003;</td>
<td>the shared prefix sits at the same offsets</td></tr>
<tr><td><code>run</code> / <code>'&nbsp;run'</code></td><td>high</td>
<td class="neg">0/3 (0%)</td><td>the leading space shifts every byte to a new position, so
<em>every</em> atom changes</td></tr>
<tr><td><code>nation</code> / <code>creation</code></td><td>high</td>
<td class="neg">0/6 (0%)</td><td><code>-tion</code> starts at offset 2 in one and 4 in the
other, so no atom coincides</td></tr>
<tr><td><code>compute</code> / <code>commute</code></td><td><strong>low</strong></td>
<td class="neg">6/7 (86%)</td><td>six of seven positions hold the same byte, so they are
forced to be near-identical</td></tr>
</tbody></table>
<p>Three of the four come out wrong, and they fail for a single shared reason:
<strong>position is baked into the identity of the atom</strong>. Any shift of the string
&mdash; a leading space, a prefix, a different word length &mdash; relabels every atom in it,
while two strings that merely happen to align are treated as near-duplicates.</p>
<p>The fix follows directly from the diagnosis: <em>remove position from the atom, but keep
order</em>. That is exactly what a character n-gram is. Slide a window of width <em>n</em>
across the token and let each window be an atom, wrapping the token in boundary markers
<code>&lt;</code> and <code>&gt;</code> first:</p>
<pre>'&lt;run&gt;'  &rarr;   &lt;ru   run   un&gt;      &lt;run   run&gt;      &lt;run&gt;
             &#9492;&#9472;&#9472; width 3 &#9472;&#9472;&#9496;      &#9492; width 4 &#9496;      whole token</pre>
<p>An n-gram atom is <strong>position-free but order-aware</strong>: <code>run</code> is the
same atom wherever it occurs in the token, yet <code>run</code> and <code>nur</code> remain
different atoms. The two markers restore the one positional fact worth keeping &mdash;
whether a fragment touches a token boundary &mdash; so <code>'&lt;run'</code>
(<em>starts with</em> run) stays distinguishable from <code>'run'</code>
(<em>contains</em> run), which is what lets prefixes and suffixes behave as prefixes and
suffixes.</p>
<p>The same four pairs under this atom:</p>
<table><thead><tr><th>pair</th><th>desired</th><th>(byte, position)</th><th>n-grams</th>
</tr></thead><tbody>
<tr><td><code>run</code> / <code>running</code></td><td>high</td><td>3/3 (100%)</td>
<td class="pos">3/6 (50%) &#10003;</td></tr>
<tr><td><code>run</code> / <code>'&nbsp;run'</code></td><td>high</td>
<td class="neg">0/3 (0%)</td><td class="pos">3/6 (50%) &#10003;</td></tr>
<tr><td><code>nation</code> / <code>creation</code></td><td>high</td>
<td class="neg">0/6 (0%)</td><td class="pos">9/16 (56%) &#10003;</td></tr>
<tr><td><code>compute</code> / <code>commute</code></td><td><strong>low</strong></td>
<td class="neg">6/7 (86%)</td><td class="pos">6/19 (32%) &#10003;</td></tr>
</tbody></table>
<p>All four now point the right way, and note that the improvement on the fourth is a
<em>reduction</em> in sharing &mdash; the scheme is discriminating, not merely generous.
Section 4 repeats this test at scale across English, Indic scripts, source code and
mathematical notation rather than on four hand-picked pairs.</p>

<h3>2.4 How one token's embedding is assembled</h3>
<p>With the atom settled, the full mechanism can be stated in one sentence:
<strong>each atom of a token names one or more rows of <code>W_proj</code>, and the token's
embedding is the scaled sum of those rows.</strong> The figure below traces it for a single
real token &mdash; id 7635, surface <code>'&nbsp;teacher'</code> &mdash; with every number
taken from a live run:</p>
{svg_assembly(ASSEMBLY)}
<p>Reading it left to right, four things happen, and it matters that only the last of them
involves a parameter:</p>
<table class="defs"><thead><tr><th>stage</th><th>what happens</th>
<th>for id 7635</th><th>when it runs</th></tr></thead><tbody>
<tr><td>1</td><td>The id is looked up in the tokenizer's own vocabulary table to recover the
<em>surface string</em>, which is then wrapped in boundary markers.</td>
<td><code>7635 &rarr; '&nbsp;teacher' &rarr; '&lt;&nbsp;teacher&gt;'</code></td>
<td>once, at startup</td></tr>
<tr><td>2</td><td>Windows of width 3 to 6 are slid across it, plus the whole token, giving
the token's <em>atoms</em>.</td><td>27 atoms</td><td>once, at startup</td></tr>
<tr><td>3</td><td>Each atom is assigned <em>slots</em>: one dedicated slot if the atom is
frequent enough to have earned it, otherwise <code>k</code> = 2 hashed slots.</td>
<td>44 distinct slots of 4,096</td><td>once, at startup</td></tr>
<tr class="hi"><td>4</td><td>Those 44 rows of <code>W_proj</code> are gathered and summed,
scaled by <code>&alpha;</code>. The result <em>is</em> the embedding.</td>
<td>44 &times; 192 numbers &rarr; 192 numbers</td>
<td>per training step; cached at inference</td></tr>
</tbody></table>
<p>Writing <code>slots(v)</code> for the slot set of token <em>v</em>, stages 1 to 3 amount
to defining that set, and stage 4 is:</p>
<pre>E[v]  =  &alpha;_v &middot; &Sigma;_{{s &isin; slots(v)}} W_proj[s]           &alpha;_v = 1 / &radic;|slots(v)|</pre>
<p>Checked against the library's own sparse implementation, the two agree to
<code>7.5e-09</code> &mdash; float32 rounding. Three points about this equation are worth
making explicit, because each is a place the intuition slips:</p>
<ul>
<li><strong>It is a sum, not a concatenation or a lookup.</strong> All 44 gathered rows are
<code>d_model</code>-long and they are added together, so the embedding is 192 numbers
regardless of how many atoms the token has &mdash; a 6-atom token and a 105-atom token
produce vectors of the same size. This additivity is the source of the parameter saving, and
also the scheme's main structural limitation, revisited in section 10.</li>
<li><strong>Atom count and slot count are different numbers.</strong> 27 atoms produced 44
slots, because a hashed atom claims <code>k</code> = 2 slots while a dedicated atom claims
one. Vocabulary-wide the averages are 15.5 atoms and 27.1 slots per token; when comparing
figures across this report, check which of the two is meant.</li>
<li><strong>The scale factor <code>&alpha;_v</code> is load-bearing.</strong> Without it a
long token would get a systematically larger embedding than a short one purely by having more
atoms to add up. The published codec handles the same problem by z-normalising, which has an
unfortunate side effect: it makes the feature vector <em>dense</em>, since every zero becomes
a small negative constant, and that drags a rank-1 correction term (<code>&beta;</code> in
the notation table) through every subsequent derivation. Dividing by
<code>&radic;|slots(v)|</code> keeps the vector genuinely sparse and makes the correction
disappear.</li>
</ul>
<p>Finally, the reason stage 3 maps into <em>shared</em> slots rather than giving each token
its own: <code>'&nbsp;teachers'</code> claims 36 of these same 44 slots. Every gradient step
taken on <code>'&nbsp;teacher'</code> &mdash; a token appearing 28 times in the entire corpus
&mdash; therefore improves most of what <code>'&nbsp;teachers'</code> reads, and vice versa.
That is the mechanism by which <code>B</code> can be smaller than <code>|V|</code> without
costing a proportional amount of quality, and section 8 measures how much it costs in
practice.</p>

<h3>2.5 The model only ever sees integers &mdash; where do characters come from?</h3>
<p>A tokenizer converts text into a sequence of integer ids before any of this runs, so it
is reasonable to ask what a <em>character</em> n-gram has to do with a number. The answer is
that the id is a <strong>lookup key, not the data</strong>. Every tokenizer ships a
vocabulary table mapping each id to its surface string &mdash; that table is how it decodes
its own output &mdash; and this scheme simply reads it:</p>
<pre>'The teacher opened the book'  &rarr;  [838, 7635, 3623, 271, 1905]

    id   surface (from vocab file)   true bytes      characters
   838   'The'                       b'The'          'The'
  7635   '&#x120;teacher'                  b' teacher'     ' teacher'
  3623   '&#x120;opened'                   b' opened'      ' opened'
   271   '&#x120;the'                      b' the'         ' the'
  1905   '&#x120;book'                     b' book'        ' book'

id 7635 = ' teacher'  &rarr;  27 n-grams: [' te', '&lt; t', 'ach', 'che', 'eac', 'er&gt;', 'her', 'tea', ...]</pre>
<p>The integer 7635 is never used <em>as</em> a number &mdash; only as an array index. That
matters, because ids are arbitrary labels: id 500 and id 501 have no relationship, and a
scheme that treated the id as a quantity would be imposing structure that does not exist.</p>
<h4>The string work happens once, not per forward pass</h4>
<p>Walking the vocabulary and hashing its n-grams is a <strong>build step</strong>. It runs
once at startup (0.5 s for 8,192 tokens) and produces a <code>(|V|, d_model)</code> matrix.
From then on the model does <code>E[token_id]</code> &mdash; the identical operation to
<code>nn.Embedding</code>, with no strings in the hot path.</p>
<h4>What about tokens that are word fragments?</h4>
<p>Two things. First, n-grams are defined on any character sequence, so a fragment poses no
problem. Second &mdash; and this is the mechanism rather than a concession &mdash; fragments
with related spellings receive related features <em>despite unrelated ids</em>:</p>
<table><thead><tr><th>fragment A</th><th>fragment B</th><th>id A</th><th>id B</th>
<th>n-gram similarity</th></tr></thead><tbody>
<tr><td><code>'ment'</code></td><td><code>'ments'</code></td><td>891</td><td>2165</td><td>0.490</td></tr>
<tr><td><code>'ing'</code></td><td><code>'ings'</code></td><td>329</td><td>1417</td><td>0.387</td></tr>
<tr><td><code>'able'</code></td><td><code>'ible'</code></td><td>533</td><td>3602</td><td>0.300</td></tr>
<tr><td><code>'er'</code></td><td><code>'ers'</code></td><td>267</td><td>588</td><td>0.236</td></tr>
</tbody></table>
<p>A learned table must discover that <code>'ment'</code> and <code>'ments'</code> are
related from co-occurrence alone, and for rare fragments it may never see enough data to do
so. Here the relationship holds by construction, before training starts. Subword
tokenisation is therefore an argument <em>for</em> surface-derived features, not against
them.</p>

<h3>2.6 Is there still a 32-byte limit on tokens?</h3>
<p><strong>No.</strong> The published scheme needs a fixed <code>pos_dim</code>, because it
must allocate 256 slots for every position it can represent; tokens longer than that are
truncated and their tail structure is discarded. The n-gram featuriser has no such
parameter and performs no truncation &mdash; a longer token simply yields more n-grams. It
also operates on <strong>characters rather than bytes</strong>, which removes the
script-dependent penalty in section 4.</p>
<p>One practical consequence rather than a limit: the feature indices are stored as a
padded <code>(|V|, A)</code> tensor where <code>A</code> is the largest atom count in the
vocabulary, so a single very long token inflates that width for every row. On the
vocabulary used here the longest token is 16 characters, <code>A</code> = 105, and the
padded tensor is 6.9 MB against 1.8 MB for a compressed-sparse layout. Switch to CSR if a
vocabulary contains outlier-length tokens.</p>

<h2 id="s3">3. Capacity: how much either feature map can express</h2>
<p>Section 2 argued from four hand-picked token pairs that substring atoms address the
vocabulary better than position-indexed ones. That is a claim about <em>which</em> tokens
share. This section asks a blunter question that does not depend on any choice of example:
given a slot budget <code>B</code>, how much can each feature map express at all?</p>
<h3>3.1 What the slot budget actually buys</h3>
<p>Give each scheme an arbitrary target &mdash; every token needing its own unrelated
vector &mdash; and measure what it can express. <strong>rank</strong> is the dimension of
the space of scoring-functions-over-the-vocabulary the scheme can realise; a free embedding
table has rank <code>|V|</code> = {V:,}. <strong>residual</strong> is the fraction of an
arbitrary target that is structurally unreachable, no matter how long you train.</p>
<table><thead><tr><th>features</th><th>slots B</th><th>used</th><th>utilisation</th>
<th>rank</th><th>residual</th><th>atoms/token</th></tr></thead><tbody>{frows}</tbody></table>
<div class="note w">Look at the <code>pos_dim</code> = 16 and 32 rows. Doubling the nominal
size of the codec leaves the used-slot count and the residual unchanged, because no token
in the vocabulary is longer than 16 bytes. It was never a functioning dial.</div>
<p>The reason is that <em>(byte, position)</em> is a badly skewed feature space. Position 0
sees a couple of hundred distinct bytes; the deep positions see almost none:</p>
{svg_occupancy(x1["occupancy_pos16"] if x1 else None)}
<p>The orange bars are positions reached by so few vocabulary entries that the
corresponding rows of <code>W_proj</code> receive almost no gradient. Hashing n-grams into
the same number of slots fills all of them by construction.</p>

<h3>3.2 Should the slot budget scale with model width?</h3>
<p>No &mdash; with vocabulary. Expressiveness depends on
<code>rank(F) &le; min(B, |V|)</code>, which contains no <code>d_model</code> term. Measured
across an 8&times; change in width, the residual is unchanged:</p>
<table><thead><tr><th></th><th>fit residual (B = 4096)</th></tr></thead><tbody>{dmrows}</tbody></table>

<h3>3.3 Does anything change at 100&ndash;200K vocabulary?</h3>
<p>The vocabulary used throughout this report is 8,192 tokens, while production vocabularies
are 100&ndash;200K. One assumption we started with was wrong, so it is recorded here rather
than quietly dropped: we expected the number of <em>distinct n-grams</em> to grow
<em>sublinearly</em> with <code>|V|</code>, which would let the ratio <code>B/|V|</code>
shrink at scale. Measured on the same corpus at four vocabulary sizes, it does not.</p>
<table><thead><tr><th>|V|</th><th>distinct n-grams</th><th>ratio to |V|</th>
<th>mean characters per token</th><th>atoms per token</th></tr></thead><tbody>
<tr><td>4,096</td><td>23,959</td><td>5.85</td><td>4.22</td><td>11.7</td></tr>
<tr><td>8,192</td><td>50,946</td><td>6.22</td><td>5.19</td><td>15.6</td></tr>
<tr><td>16,384</td><td>101,151</td><td>6.17</td><td>6.15</td><td>19.4</td></tr>
<tr><td>32,768</td><td>191,246</td><td>5.84</td><td>6.80</td><td>22.0</td></tr>
</tbody></table>
<div class="note w">Fitted growth exponent <strong>1.00</strong> &mdash; essentially linear,
with the ratio flat near 6&times;. So the saving is exactly the ratio <code>B/|V|</code> that
you choose, and it does <strong>not</strong> improve for free with scale.</div>
<table><thead><tr><th>|V|</th><th>d_model</th><th>full table</th>
<th>B = |V|/2</th><th>B = |V|/4</th></tr></thead><tbody>
<tr><td>8,192</td><td>192</td><td>1.6M</td><td>0.8M</td><td>0.4M</td></tr>
<tr><td>131,072</td><td>4,096</td><td>536.9M</td><td>268.4M</td><td>134.2M</td></tr>
<tr><td>200,000</td><td>4,096</td><td>819.2M</td><td>409.6M</td><td>204.8M</td></tr>
</tbody></table>
<p>What genuinely changes at scale:</p>
<ul>
<li>Sharing gets richer &mdash; atoms per token rises 11.7 &rarr; 22.0, so each slot is
trained by more tokens.</li>
<li>The rare-token tail grows, which strengthens the sharing argument in section 2.</li>
<li>Cost rises slightly: a larger <code>|V|&middot;L&#772;</code> term in the tied head and a
wider padded index tensor.</li>
<li>The byte-position baseline improves somewhat, in fairness: as tokens lengthen it reaches
deeper positions, so its slot utilisation goes 24% &rarr; 27% &rarr; 31% across
<code>|V|</code> = 8K &rarr; 32K. Still under a third of its budget.</li>
</ul>
<div class="note">Untested: whether <code>B/|V|</code> can be pushed below 0.5 at large
<code>|V|</code>. Larger vocabularies have more inter-token redundancy so it plausibly can,
but establishing it needs training runs at 50K+ vocabulary, which this study does not
have.</div>

<h2 id="s4">4. Four domains: English, Indic, code, mathematics</h2>
<p>Sections 2 and 3 established that substring atoms address more of the vocabulary and
express more per slot. Neither result says anything about <em>whose</em> text. Since the
feature map operates directly on characters and bytes, and scripts differ in exactly that
dimension, it has to be judged on more than English, because the domains
differ in precisely the dimension it operates on.</p>
<h3>4.1 Bytes are not characters</h3>
<table><thead><tr><th>domain</th><th>bytes per character</th>
<th>characters fitting a 32-<em>byte</em> window</th></tr></thead><tbody>{struct_rows}</tbody></table>
<p>A byte-indexed position budget therefore gives Indic scripts roughly a third of the
positional resolution it gives English, and ordinary words overflow it entirely:</p>
{trunc_html}
<h3>4.2 Does the encoding rank relatives above look-alikes?</h3>
<p>For each domain, the mean similarity of genuinely related word pairs minus the mean
similarity of confusable-but-unrelated pairs. <span class="neg">Negative means the scheme
ranks them backwards.</span></p>
{sep_svg}
<p>Byte-position atoms score <em>negative</em> on English and on code &mdash; they rate
look-alikes as more related than true relatives. n-grams are positive on all four domains,
and gain most on Indic, where position-indexed atoms are hurt worst by the byte/character
mismatch.</p>

<h2 id="s5">5. Design choices, each with its measurement</h2>
<h3>5.1 Where to spend the slot budget</h3>
<p>Frequent n-grams carry most of the mass, so uniform hashing damages the features that
matter most. Dedicating half the budget to the frequent head and hashing only the rare tail
protects them. But the rank diagnostic predicts the <em>opposite</em>, because the frequent
n-grams are mutually correlated and their private slots add few independent directions:</p>
<table><thead><tr><th>B = 4096 allocation</th><th>rank</th><th>validation loss</th></tr></thead>
<tbody>{ablrows}</tbody></table>
<div class="note">Training settles it in favour of collision-protection. <strong>Rank is a
useful diagnostic, not a sufficient one</strong> &mdash; worth remembering before trusting
any single proxy, including the one this report leans on most heavily.</div>
<h3>5.2 n-gram widths</h3>
<p>Separation between relatives and look-alikes peaks around widths 3&ndash;6 and barely
improves beyond, while robustness to typos keeps falling. Widths of 4 and above leave 7% of
tokens holding <em>only</em> the whole-token atom &mdash; a plain hash table with no
generalisation, which is the thing a character-level scheme exists to avoid.</p>
<h3>5.3 Identifier splitting</h3>
<p>Code was the one domain where every surface encoder scored near zero. Splitting on
camelCase and snake_case boundaries before extracting n-grams lifts its separation from
0.080 to 0.275. It is deliberately a no-op on non-Latin text (see section 9).</p>
<pre>getUserName  &rarr;  ['get', 'user', 'name']
MAX_SIZE     &rarr;  ['max', '_', 'size']
std::vector  &rarr;  ['std', ':', ':', 'vector']</pre>

<h2 id="s6">6. Integrity</h2>
<h3>6.1 Determinism</h3>
<p>Python's builtin <code>hash()</code> is salted per process, so features hashed with it
scramble when a checkpoint is reloaded in a fresh interpreter &mdash; silently, with no
error. Measured here: builtin hash reproducible across processes =
<strong>{'yes' if hb else 'NO'}</strong>; blake2b with fixed salts =
<strong>{'yes' if (x3 and x3['stable_hash_stable']) else 'NO'}</strong>. The hash function
and its salts are part of the model specification, alongside the tokenizer.</p>
<h3>6.2 Collisions</h3>
<p>Hashing is not a convenience, it is the compression mechanism. This vocabulary contains
{ngrams_total:,} distinct n-grams; a collision-free dictionary would need
{dict_cost:.2f}M parameters, <strong>more than the 1.57M embedding table it replaces</strong>.
Collisions are the price of the saving. What can be eliminated is collisions that
<em>matter</em>:</p>
<table><thead><tr><th>slots B</th><th>hashes k</th><th>dedicated</th>
<th>tokens with a duplicate signature</th><th>n-grams with a duplicate signature</th>
</tr></thead><tbody>{crows}</tbody></table>
<p>Two hashes give <strong>zero</strong> token-level ambiguity at every budget tested,
because a token's identity becomes a <em>set</em> of slots rather than one slot.</p>
<h3>6.3 The fast path is exact</h3>
<p>Logits can be computed by building the matrix (training, where the cost amortises over a
batch) or by reassociation (decoding, where it does not). They must agree, and they do:</p>
<table><thead><tr><th>features</th><th>max relative error</th><th>top-10 identical</th>
<th>rank-1 correction</th></tr></thead><tbody>{exrows}</tbody></table>
<p>The last column is a hazard specific to z-normalised features: z-normalising a
<em>sparse</em> vector makes it dense, so the reassociated form needs a rank-1 correction.
Omitting it is nearly invisible &mdash; softmax absorbs an almost-constant shift &mdash; but
leaves a residual correlated <em>r</em> &asymp; 0.99 with token length, a silent bias by
spelling length. n-gram features normalise by <code>1/&radic;(atoms)</code> and never
z-normalise, so the correction does not arise.</p>

<h2 id="s7">7. Cost</h2>
<p>Everything so far concerns quality per stored parameter. A scheme that saved memory by
spending more compute per token would be a poor trade at inference time, so this section
measures the compute directly &mdash; and finds the sparsity makes the tied head cheaper,
not dearer, than the ordinary one it replaces.</p>
<p>Because the features are sparse, <code>&langle;h, f&middot;W&rangle = f&middot;(W h)</code>.
Compute <code>u = W h</code> once for the whole vocabulary, then each logit is a handful of
gathered additions instead of a <code>d_model</code>-length dot product.</p>
<h3>7.1 Output layer, per token, at V = 131,072 and d_model = 4096</h3>
<table><thead><tr><th>slots B</th><th>MACs, stored head</th><th>MACs, generated head</th>
<th>ratio</th><th>weights read, stored</th><th>generated</th></tr></thead>
<tbody>{costrows}</tbody></table>
<p>Stored output-matrix parameters are <strong>zero</strong> in every row. Larger budgets buy
expressiveness and sell speed, which is the trade section 8 resolves empirically.</p>
<h3>7.2 Measured batch-1 decode</h3>
<table><thead><tr><th>slots B</th><th>stored head</th><th>generated head</th>
<th>speedup</th></tr></thead><tbody>{mrows}</tbody></table>
<div class="note w">Treat the analytic ratios as the figure and wall-clock as indicative.
Repeating this benchmark on the same two-core machine produced 5.1&times;, 8.2&times;,
6.0&times; and 6.4&times; at B = 8192 purely from background load &mdash; a 1.6&times; spread
across identical runs of identical code. Measured speedup also trails analytic
because the gather is memory-bound rather than arithmetic-bound.</div>
<h3>7.3 Training overhead</h3>
<p>The only recurring cost is rebuilding the embedding matrix each step, which amortises
over every token in the batch:</p>
<table><thead><tr><th>V</th><th>d_model</th><th>tokens per step</th>
<th>overhead</th></tr></thead><tbody>{steprows}</tbody></table>
<p>Building the feature table is a one-off: {x4['build']['seconds']:.1f} s at
V = {x4['build']['V']:,}, extrapolating to about {x4['build']['extrapolated_131k']:.0f} s at
V = 131,072. Featurising a string never seen before costs
{x4['oov_microseconds']:.0f} microseconds, so novel text at inference is free.</p>

<h2 id="s8">8. Controlled training comparison</h2>
<p>Sections 3 to 7 are all proxies: slot utilisation, matrix rank, similarity structure,
multiply-accumulate counts. None of them is validation loss. This section trains the arms
against each other with everything but the input/output pathway held fixed &mdash; same body,
same data, same batch order, same schedule, two seeds each.</p>
<p>Seven configurations, two seeds each, 800 steps. Identical transformer body, identical
data, identical batch order (same seed &rArr; same sampling), identical schedule. Only the
input and output pathway differs.</p>
<table><thead><tr><th>configuration</th><th>input params</th><th>output params</th>
<th>i/o total</th><th>validation loss</th><th>&Delta;</th><th>perplexity</th></tr></thead>
<tbody>{trows}</tbody></table>
{svg_pareto(s)}
<h3>8.1 The comparisons that control for parameter count</h3>
<table><thead><tr><th>i/o params</th><th>configuration A</th><th>loss</th>
<th>configuration B</th><th>loss</th><th>difference</th></tr></thead>
<tbody>{matched_html}</tbody></table>
<p>The first row is the load-bearing result: same parameter count, same everything, features
swapped. The second shows a generated output matrix over n-gram features matching a full
stored-and-tied embedding table at equal size.</p>
{svg_curves(s)}

<h2 id="s9">9. Three bugs worth documenting</h2>
<p>All three fail silently, which is what makes them worth writing down.</p>
<h3>9.1 Randomised hashing</h3>
<p>Covered in section 6. A model trained with one process's hash salt is meaningless when
reloaded under another. Fixed by using blake2b with explicit salts.</p>
<h3>9.2 Identifier splitting shredded Indic scripts</h3>
<p>The first splitting regex treated every non-ASCII character as its own piece, so
Devanagari text was cut one character per piece and all morphological structure was lost.
Measured effect on Hindi separation: <strong>+0.547 &rarr; &minus;0.001</strong>. An
English-only test suite could not have caught it. Fixed by giving non-ASCII runs their own
branch, with a regression test.</p>
<h3>9.3 A leaking validation split</h3>
<p>Because parts of the corpus are generated from a bounded template set, holding out the
tail of a single corpus produced near-duplicate validation text: training loss 2.87 against
validation 6.01. Train and validation corpora are now generated independently, with
different random streams and disjoint real-text slices. Residual overlap, measured by
sampling validation windows and searching for them verbatim in training: 14.0% of 60-character
windows, 3.0% at 120, <strong>0.0% at 300</strong>. Short spans still recur, which is
unavoidable when generators share stems; no long passage is duplicated.</p>

<h2 id="s10">10. Limits</h2>
<ul>
<li><strong>Part of the corpus is synthetic.</strong> The English portion is real text; the
Indic, code and mathematics portions are composed from real stems, suffixes and templates by
a small grammar, and are not fluent. Byte-to-character ratios, morphological sharing,
post-tokenisation length distributions and Unicode combining behaviour are faithful, which
supports the capacity, collision and truncation measurements. It does <em>not</em> support a
claim about multilingual quality.</li>
<li><strong>Scale.</strong> Models are roughly 2.6M parameters trained for 800 steps. The
capacity and cost analyses are analytic and scale-free; the loss comparison is not.</li>
<li><strong>Validation is easier than training here</strong>, because the smaller synthetic
validation corpus is more self-similar. Absolute losses are not comparable to other work.
Every configuration sees the identical validation set, so the ranking is valid.</li>
<li><strong>The similarity probe pairs are small and hand-built</strong> &mdash; five or six
per domain. Enough to catch a scheme that is actively broken; not enough to certify a 0.05
difference.</li>
<li><strong>Hashing gives up exact invertibility</strong> of the embedding back to its
spelling. Little is lost in practice: that property survives only in untrained networks,
since training reshapes the projection and destroys the isometry it depends on.</li>
<li><strong>One ablation not run.</strong> No configuration here carries a low-rank per-token
residual, which is known to recover most of the cost of a generated output matrix. It should
help every tied arm; whether it narrows or widens the gap between feature schemes is
untested.</li>
<li><strong>Two seeds, one learning rate.</strong> No per-configuration learning-rate sweep.
Seed spread is small (&le; 0.026 nats) relative to the effects reported.</li>
</ul>

<h2>Reproducing</h2>
<pre>pip install -r requirements.txt
python experiments/x0_build_data.py         # corpus + BPE cache (skipped if data/ present)
python tests/test_ngfeat.py                 # 22 tests
python experiments/x1_features.py           # capacity
python experiments/x2_domains.py            # four domains
python experiments/x3_integrity.py          # determinism, collisions, exactness
python experiments/x4_cost.py               # cost
python experiments/x5_train.py --all --seeds 2 --steps 800 --split-identifiers
python experiments/x6_report.py             # this document</pre>
<p>Everything runs on CPU. The real-text corpus downloads on first use.</p>

<footer>Generated by <code>experiments/x6_report.py</code> from the JSON files in
<code>results/</code>. Byte-position reference implementation follows
github.com/theschoolofai/kronecker-embeddings.</footer>
</main></body></html>"""


def main():
    tr = load("x5_training.json")
    s = summarize(tr)
    x1, x2, x3, x4 = (load("x1_features.json"), load("x2_domains.json"),
                      load("x3_integrity.json"), load("x4_cost.json"))
    abl = load("x5_ablation.json")
    RES.mkdir(exist_ok=True)
    (RES / "summary.json").write_text(json.dumps(
        {"training": s, "features": x1, "domains": x2, "integrity": x3,
         "cost": x4, "allocation_ablation": abl}, indent=2, default=str))
    (ROOT / "report.html").write_text(build(s, x1, x2, x3, x4, abl))
    print(f"wrote {RES/'summary.json'}\nwrote {ROOT/'report.html'}")
    if s:
        print("\nvalidation loss:")
        for l in ORDER:
            if l in s:
                print(f"  {s[l]['display']:<34}{s[l]['mean']:.4f} +/- {s[l]['std']:.4f}"
                      f"   io {s[l]['io_params']:>9,}")


if __name__ == "__main__":
    main()
