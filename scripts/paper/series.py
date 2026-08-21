"""Single source of truth for paper figure/table styling.

Every plotted series (method, scope, baseline) is defined ONCE here with a
colour, marker and dash pattern, plus a fixed global ORDER. The same method is
therefore drawn identically and appears in the same order in every figure.

Encoding convention (design guidance -> identity never colour-alone):
  * COLOUR   = method / emission identity   (GMM-marg, GBM-mean, ...)
  * DASH     = training / filter regime     (clean=dashed, augmented=solid,
                                             references dashed/dotted)
  * MARKER   = per-series secondary encoding (so colour-blind & grey-print safe)

Colours are the viridis samples + two matching accents supplied by the user;
change a value in COLORS or a series' `color` and every figure updates on the
next `build_latex.py` run.  Run this module directly to (re)write
`figures/tex/series.tex` and `figures/tex/pgfstyle.tex`.
"""
from pathlib import Path

FIG_TEX = Path(__file__).resolve().parents[2] / "figures" / "tex"

# ------------------------------------------------------------------ colours ---
# viridis ramp (violet->yellow) + two matching accents; RGB 0-255.
COLORS = {
    "viridisViolet": (68, 1, 84),
    "viridisBlue":   (59, 82, 139),
    "viridisTeal":   (33, 145, 140),
    "viridisGreen":  (94, 201, 98),
    "viridisYellow": (253, 231, 37),
    "matchingRed":   (208, 31, 60),    # D01F3C  -- reserved for OUR method
    "matchingOrange": (255, 192, 119),  # FFC077  -- kinematics-only reference
    "refGray":       (120, 120, 120),  # floors / reference lines
}

# --------------------------------------------------------------- registries ---
# Each series: latex style key -> dict(color, mark, dash, label, order).
# `csv` maps the raw CSV token(s) (column header or `method`/`scope` cell) to
# this style so build_latex.py can rename to a clean .dat column = the key.
#
# ORDER is global: any subset of series renders legend/columns in this order.

# marks kept visually distinct; dashes: solid | dashed | dotted | densely dashed
_M = dict  # brevity

SERIES = {
    # -- our method (headline, always red) -----------------------------------
    "gmmMarg":  _M(color="matchingRed",   mark="*",         dash="solid",
                   label="GMM-marg", order=1, csv=["GMM-marg"]),
    # -- kinematics-only reference -------------------------------------------
    "gmmKin":   _M(color="matchingOrange", mark="triangle*", dash="dashed",
                   label="GMM (kin.\\,only)", order=2, csv=["GMM-kin"]),
    # -- generative GMM + imputation -----------------------------------------
    "gmmSent":  _M(color="viridisViolet", mark="square*",   dash="solid",
                   label="GMM-sentinel", order=3, csv=["GMM-sentinel"]),
    "gmmMean":  _M(color="viridisViolet", mark="square*",   dash="dotted",
                   label="GMM-mean", order=4, csv=["GMM-mean"]),
    "gmmLOCF":  _M(color="viridisViolet", mark="square*",   dash="densely dashed",
                   label="GMM-LOCF", order=5, csv=["GMM-LOCF"]),
    # -- discriminative GBM + imputation (colour=impute, dash=train regime) ---
    "gbmSent":  _M(color="viridisTeal",   mark="star",      dash="solid",
                   label="GBM-sentinel", order=6, csv=["GBM-sentinel"]),
    "gbmMean":  _M(color="viridisBlue",   mark="o",         dash="solid",
                   label="GBM-mean", order=7, csv=["GBM-mean"]),
    "gbmLOCF":  _M(color="viridisGreen",  mark="diamond*",  dash="solid",
                   label="GBM-LOCF", order=8, csv=["GBM-LOCF"]),
    # train-dropout regime variants: same method colour, dash = clean/aug
    "gbmSentClean": _M(color="viridisTeal",  mark="star",     dash="dashed",
                       label="GBM-sentinel (clean)", order=6, csv=["GBM-sent(clean)"]),
    "gbmSentAug":   _M(color="viridisTeal",  mark="star",     dash="solid",
                       label="GBM-sentinel (aug.)", order=6, csv=["GBM-sent(aug)"]),
    "gbmMeanClean": _M(color="viridisBlue",  mark="o",        dash="dashed",
                       label="GBM-mean (clean)", order=7, csv=["GBM-mean(clean)"]),
    "gbmMeanAug":   _M(color="viridisBlue",  mark="o",        dash="solid",
                       label="GBM-mean (aug.)", order=7, csv=["GBM-mean(aug)"]),
    "gbmLOCFClean": _M(color="viridisGreen", mark="diamond*", dash="dashed",
                       label="GBM-LOCF (clean)", order=8, csv=["GBM-LOCF(clean)"]),
    "gbmLOCFAug":   _M(color="viridisGreen", mark="diamond*", dash="solid",
                       label="GBM-LOCF (aug.)", order=8, csv=["GBM-LOCF(aug)"]),
    # -- consistency-study series --------------------------------------------
    "filterGMM":  _M(color="matchingRed",  mark="*",        dash="solid",
                     label="filter-GMM", order=1, csv=["filter-GMM"]),
    "perFrameGBM": _M(color="viridisBlue", mark="diamond*", dash="densely dashed",
                      label="per-frame GBM", order=6, csv=["per-frame GBM"]),
    "filterGBM":  _M(color="viridisBlue",  mark="o",        dash="solid",
                     label="filter-GBM", order=7, csv=["filter-GBM"]),
    "filterGbmIid":    _M(color="viridisBlue", mark="o", dash="solid",
                          label="filter-GBM (iid)", order=7, csv=["filterGBM_iid"]),
    "filterGbmBursty": _M(color="viridisBlue", mark="o", dash="densely dashed",
                          label="filter-GBM (bursty)", order=7, csv=["filterGBM_bursty"]),
    # -- baselines-comparison dropout panel (iid/bursty variants of the two methods) --
    "filterGmmIid":    _M(color="matchingRed", mark="*", dash="solid",
                          label="filter-GMM (iid)", order=1, csv=["filterGMM_iid"]),
    "filterGmmBursty": _M(color="matchingRed", mark="*", dash="densely dashed",
                          label="filter-GMM (bursty)", order=1, csv=["filterGMM_bursty"]),
    "perFrameGbmIid":    _M(color="viridisBlue", mark="diamond*", dash="densely dashed",
                            label="per-frame GBM (iid)", order=6, csv=["perFrameGBM_iid"]),
    "perFrameGbmBursty": _M(color="viridisBlue", mark="diamond*", dash="dotted",
                            label="per-frame GBM (bursty)", order=6, csv=["perFrameGBM_bursty"]),
    "stackedGBM": _M(color="viridisTeal",  mark="square*",  dash="solid",
                     label="stacked-GBM", order=10, csv=["stacked-GBM", "stackGBM"]),
    # -- external baselines ---------------------------------------------------
    "rule":       _M(color="matchingOrange", mark="triangle*", dash="dashed",
                     label="lateral-velocity threshold", order=12, csv=["rule"]),
    "stackShort": _M(color="viridisTeal", mark="square*", dash="solid",
                     label="stacked-GBM (0.4\\,s)", order=10, csv=["stackGBM_0.4s"]),
    "stackLong":  _M(color="viridisTeal", mark="square*", dash="densely dashed",
                     label="stacked-GBM (1.6\\,s)", order=10, csv=["stackGBM_1.6s"]),
    "stackIid":   _M(color="viridisTeal", mark="square*", dash="solid",
                     label="stacked-GBM (iid)", order=10, csv=["stackGBM_iid"]),
    "stackBursty": _M(color="viridisTeal", mark="square*", dash="densely dashed",
                      label="stacked-GBM (bursty)", order=10, csv=["stackGBM_bursty"]),
    # -- floor / prior (always grey, recessive) ------------------------------
    "floor":    _M(color="refGray", mark="none", dash="dotted",
                   label="floor (prior)", order=99, csv=["floor"]),
}

# ordered scope ramp (sequential: fewest->most features == violet->yellow).
SCOPES = {
    "kinematics":     _M(color="viridisViolet", mark="*",         dash="solid",
                         label="kinematics (4)", order=1, csv=["kinematics"]),
    "compact":        _M(color="viridisTeal",   mark="triangle*", dash="solid",
                         label="compact (16)", order=2, csv=["compact"]),
    "fullCont":       _M(color="viridisGreen",  mark="diamond*",  dash="solid",
                         label="full-cont.~(20)", order=3, csv=["full_cont"]),
    "fullPresent":    _M(color="viridisYellow", mark="pentagon*", dash="solid",
                         label="full+flags (28)", order=4, csv=["full(+present)"]),
}

# generic generative/discriminative pair for the scope-size figure
SCOPE_MODELS = {
    "gmm": _M(color="viridisTeal", mark="triangle*", dash="solid", label="GMM", order=1, csv=["gmm"]),
    "gbm": _M(color="viridisBlue", mark="o",         dash="dashed", label="GBM", order=2, csv=["gbm"]),
    "cond": _M(color="matchingRed", mark="square*",  dash="dotted", label="GMM max cond.\\,\\#", order=3, csv=["cond"]),
}

ALL = {**SERIES, **SCOPES, **SCOPE_MODELS}

# reverse lookup: raw csv token -> style key (first match wins within a group).
def csv_to_key(registry=SERIES):
    out = {}
    for key, s in registry.items():
        for tok in s["csv"]:
            out.setdefault(tok, key)
    return out


def order_of(key):
    return ALL[key]["order"]


# ------------------------------------------------------------------ emit tex --
_DASH = {"solid": "solid", "dashed": "dashed", "dotted": "dotted",
         "densely dashed": "densely dashed"}


def emit_series_tex(path=None):
    path = Path(path) if path else FIG_TEX / "series.tex"
    L = ["% AUTO-GENERATED by scripts/paper/series.py -- edit there, not here.",
         "% Colour + marker + dash per series; same style used in every figure.", ""]
    for name, (r, g, b) in COLORS.items():
        L.append(f"\\definecolor{{{name}}}{{RGB}}{{{r},{g},{b}}}")
    L.append("")
    seen = set()
    for key, s in ALL.items():
        if key in seen:
            continue
        seen.add(key)
        mark = s["mark"]
        markspec = "" if mark == "none" else f", mark={mark}"
        L.append(
            f"\\pgfplotsset{{{key}/.style={{"
            f"color={s['color']}, {_DASH[s['dash']]}{markspec}}}}}")
    path.write_text("\n".join(L) + "\n")
    return path


PGFSTYLE = r"""% AUTO-GENERATED by scripts/paper/series.py -- shared axis style.
% Recessive grid/axes, small fonts, consistent legend/title across all figures.
\pgfplotsset{
  compat=1.18,
  % --- the one axis style every paper figure inherits ---
  paperaxis/.style={
    width=\paperfigwidth, height=\paperfigheight,
    tick align=outside, tick pos=left,
    axis line style={draw=black!55, line width=0.5pt},
    every tick/.style={black!55, line width=0.4pt},
    major tick length=2.4pt, minor tick length=1.2pt,
    grid=major, major grid style={draw=black!12, line width=0.4pt},
    label style={font=\small}, tick label style={font=\footnotesize},
    title style={font=\small\bfseries, yshift=1pt},
    legend style={font=\footnotesize, draw=black!30, fill=white,
                  fill opacity=0.92, text opacity=1, inner sep=2.4pt,
                  row sep=0.4pt, /tikz/nodes={inner sep=1.6pt}},
    legend cell align=left,
    every axis plot/.append style={line width=1.0pt, mark size=1.7pt,
                                   mark options={solid}},
  },
}
% default figure geometry (override per-figure before \begin{axis} if needed)
\providecommand{\paperfigwidth}{0.46\linewidth}
\providecommand{\paperfigheight}{4.2cm}
"""


def emit_pgfstyle_tex(path=None):
    path = Path(path) if path else FIG_TEX / "pgfstyle.tex"
    path.write_text(PGFSTYLE)
    return path


if __name__ == "__main__":
    FIG_TEX.mkdir(parents=True, exist_ok=True)
    p1 = emit_series_tex()
    p2 = emit_pgfstyle_tex()
    print(f"wrote {p1}\nwrote {p2}")
