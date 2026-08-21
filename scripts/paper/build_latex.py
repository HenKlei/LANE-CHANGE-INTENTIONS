"""Turn the experiment CSVs in figures/ into pgfplots-ready .dat files and
booktabs LaTeX tables.  Decoupled from the (expensive) experiment re-run: edit a
colour in series.py or a number in a CSV, re-run this, recompile -- no models
retrained.

Outputs:
  figures/tex/series.tex        (colours + per-series styles; via series.py)
  figures/tex/pgfstyle.tex      (shared axis style; via series.py)
  figures/tex/dat/*.dat         (clean-column data for \addplot table)
  figures/tex/tables/*.tex      (booktabs T1 benchmark, T2 robustness, T3 runtime)

Column tokens like "GBM-sent(clean)" are renamed to their series.py style key
(e.g. gbmSentClean) so figures do `\addplot[gbmSentClean] table[y=gbmSentClean]`.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import series as S

FIG = HERE.parents[1] / "figures"
DAT = FIG / "tex" / "dat"
TAB = FIG / "tex" / "tables"
for d in (DAT, TAB):
    d.mkdir(parents=True, exist_ok=True)

REF_H = 4
# De Cristofaro et al. (cristofaro2026prediction), TN2 (Transformer) ACCURACY at
# observation window dt_o = 2 s -- verified against the published Table 8; h = 3..6 s
# (h < 3 not reported -> blank). Their Acc is on a keep-vs-change-balanced test set
# (#LK = #LLC + #RLC), which Table 1 matches by reporting plain accuracy.
TN2 = {3: 96.70, 4: 92.53, 5: 87.75, 6: 83.92}


def _write_dat(df, cols_order, path, rename):
    """Write df to `path` as a whitespace .dat with renamed, ordered columns."""
    keep = [c for c in cols_order if c in df.columns]
    out = df[keep].rename(columns=rename)
    out = out.round(4)                                   # readable .dat, plenty for plots
    out.to_csv(path, sep=" ", index=False, na_rep="nan")
    return [rename.get(c, c) for c in keep]


def wide(csv_name, x_col, out_stem, split_col=None):
    """Wide CSV (method tokens as columns) -> one .dat (or one per split value).
    Returns {datfile_stem: [clean method keys present]}."""
    df = pd.read_csv(FIG / csv_name)
    k = S.csv_to_key(S.SERIES)
    rename = {tok: key for tok, key in k.items() if tok in df.columns}
    method_cols = sorted((c for c in rename), key=lambda c: S.order_of(rename[c]))
    made = {}
    if split_col:
        for val, sub in df.groupby(split_col):
            stem = f"{out_stem}_{val}"
            keys = _write_dat(sub, [x_col] + method_cols, DAT / f"{stem}.dat", rename)
            made[stem] = [kk for kk in keys if kk != x_col]
    else:
        keys = _write_dat(df, [x_col] + method_cols, DAT / f"{out_stem}.dat", rename)
        made[out_stem] = [kk for kk in keys if kk != x_col]
    return made


def scope_dats():
    """scope_horizon.csv (long) -> per-model wide accuracy vs horizon + size table."""
    df = pd.read_csv(FIG / "scope_horizon.csv")
    k = S.csv_to_key(S.SCOPES)                       # scope cell -> style key
    scopes = [s for s in df["scope"].unique()]
    ordered = sorted((s for s in scopes if s in k), key=lambda s: S.order_of(k[s]))
    for model in ("gmm", "gbm"):
        piv = df.pivot_table(index="H", columns="scope", values=model)
        piv = piv[[s for s in ordered]].rename(columns={s: k[s] for s in ordered})
        piv.reset_index().to_csv(DAT / f"scope_horizon_{model}.dat", sep=" ",
                                 index=False, na_rep="nan")
    return ordered, [k[s] for s in ordered]


def lead_dats():
    """lead_sweep.csv (long: d, metric, one col per method) -> one .dat per metric."""
    df = pd.read_csv(FIG / "lead_sweep.csv")
    k = S.csv_to_key(S.SERIES)
    rename = {tok: key for tok, key in k.items() if tok in df.columns}
    method_cols = sorted((c for c in rename), key=lambda c: S.order_of(rename[c]))
    made = {}
    for metric, stem in (("first-touch", "lead_firsttouch"), ("sustained", "lead_sustained")):
        made[stem] = _write_dat(df[df.metric == metric], ["d"] + method_cols,
                                DAT / f"{stem}.dat", rename)
    return made


# ----------------------------------------------------------------- tables ----
def _booktabs(header, rows, colspec, caption, label):
    L = [r"\begin{table}[htbp]", r"  \centering",
         f"  \\begin{{tabular}}{{{colspec}}}", r"    \toprule",
         "    " + " & ".join(header) + r" \\", r"    \midrule"]
    L += ["    " + " & ".join(r) + r" \\" for r in rows]
    L += [r"    \bottomrule", r"  \end{tabular}",
          f"  \\caption{{{caption}}}", f"  \\label{{{label}}}", r"\end{table}"]
    return "\n".join(L) + "\n"


def table_benchmark():
    """T1: our GMM/GBM (compact) balanced accuracy vs horizon, against TN2."""
    df = pd.read_csv(FIG / "scope_horizon.csv")
    c = df[df.scope == "compact"].sort_values("H")
    rows = []
    for _, r in c.iterrows():
        h = int(r.H)
        tn2 = f"{TN2[h]:.1f}" if h in TN2 else "--"
        rows.append([f"{h}", f"{r.gmm_acc:.1f}", f"{r.gbm_acc:.1f}", tn2])
    txt = _booktabs(
        [r"$h$ (s)", "GMM", "GBM", r"TN2\,\cite{cristofaro2026prediction}"],
        rows, "cccc",
        "Overall accuracy in percent compared to the~TN2 transformer baseline "
        "from~\\cite{cristofaro2026prediction} across different prediction horizons. "
        "For comparability with the number reported in~\\cite{cristofaro2026prediction}, "
        "accuracy here is measured on a keep-vs-change-balanced test set which matches "
        "their construction of the test data.", "tab:benchmark")
    (TAB / "t1_benchmark.tex").write_text(txt)


def table_robustness():
    """T2: balanced accuracy, per-class recall & precision, macro-F1 at selected dropout
    rates. (Belief calibration is a separate axis -- Table 4 -- so ECE is not shown here,
    to avoid confusing the raw-belief-under-dropout ECE with the calibrated results.)"""
    df = pd.read_csv(FIG / "paper_robustness_tables.csv")
    k = S.csv_to_key(S.SERIES)
    lbl = {key: S.SERIES[key]["label"] for key in S.SERIES}
    rows = []
    drop = {"floor",                            # trivial chance predictor -> caption only
            "GMM-sentinel", "GMM-mean", "GMM-LOCF"}  # GMM+imputation: dominated, kept only in fig:robustness
    for rho, sub in df.groupby("rho"):
        sub = sub[~sub.method.isin(drop)]
        rows.append([r"\multicolumn{9}{l}{\emph{dropout $\rho=" + f"{rho:g}" + r"$}}"])
        sub = sub.assign(_o=[S.order_of(k.get(m, "floor")) for m in sub.method])
        for _, r in sub.sort_values("_o").iterrows():
            name = lbl.get(k.get(r.method), r.method)
            rows.append([name, f"{r.acc:.1f}",
                         f"{r.recall_K:.1f}", f"{r.recall_L:.1f}", f"{r.recall_R:.1f}",
                         f"{r.precision_K:.1f}", f"{r.precision_L:.1f}", f"{r.precision_R:.1f}",
                         f"{r.macro_f1:.1f}"])
    txt = _booktabs(
        ["Method", r"$\mathrm{bAcc}$", r"$\mathrm{rec}_\mathrm{K}$", r"$\mathrm{rec}_\mathrm{L}$",
         r"$\mathrm{rec}_\mathrm{R}$", r"$\mathrm{pr}_\mathrm{K}$", r"$\mathrm{pr}_\mathrm{L}$",
         r"$\mathrm{pr}_\mathrm{R}$", r"$F_1^{\mathrm{macro}}$"],
        rows, "lcccccccc",
        "Balanced accuracy, per-class recall, per-class precision and macro-$F_1$ under "
        "partial neighbor dropout (compact-16; balanced eval; $h=4$\\,s; "
        "$\\rho\\in\\{0,0.4,0.8\\}$; 3 seeds; all in \\%). GMM+imputation variants "
        "(sentinel/mean/LOCF) are dominated by marginalisation and are shown only in "
        "Fig.~\\ref{fig:robustness}. Belief calibration is studied separately in "
        "Table~\\ref{tab:calibration}.", "tab:robustness")
    (TAB / "t2_robustness.tex").write_text(txt)


def table_runtime():
    df = pd.read_csv(FIG / "paper_runtime.csv")
    fmt = lambda v, p: "--" if pd.isna(v) else f"{v:.{p}f}"
    disp = {"Venn-ABERS (calib+predict)": "Venn--ABERS (calibration+prediction)",
            "GMM-filter": "filter-GMM", "GBM-filter": "filter-GBM"}   # unify naming (current CSV still has G*-filter)
    rows = [[disp.get(r.method, r.method), fmt(r.train_s, 2), fmt(r.inference_ms_per_frame, 4)]
            for _, r in df.iterrows()]
    txt = _booktabs(
        ["Stage", "Train (s)", "Inference (ms/frame)"], rows, "lcc",
        "Training and inference runtime for the~filter-GMM, filter-GBM, and~stacked-GBM "
        "methods as well as calibration and prediction time for Venn--ABERS.", "tab:runtime")
    (TAB / "t3_runtime.tex").write_text(txt)


# ----------------------------------------------------------------- figures ---
FIGDIR = FIG / "tex" / "fig"
FIGDIR.mkdir(parents=True, exist_ok=True)


def _dat_cols(stem):
    return (DAT / f"{stem}.dat").read_text().splitlines()[0].split()


def _present(stem, keys):
    """keys that are actually columns in <stem>.dat, in global registry order."""
    have = set(_dat_cols(stem))
    return sorted((k for k in keys if k in have), key=S.order_of)


def _shared_ylim(stems, keys, pad_frac=0.06):
    """Common (ymin, ymax) over the plotted `keys` across all `stems`, so paired
    panels share one y-scale (easier visual comparison). Padded by `pad_frac`."""
    lo = hi = None
    for stem in stems:
        df = pd.read_csv(DAT / f"{stem}.dat", sep=r"\s+")
        cols = [k for k in keys if k in df.columns]
        if not cols:
            continue
        smin, smax = float(df[cols].min().min()), float(df[cols].max().max())
        lo = smin if lo is None else min(lo, smin)
        hi = smax if hi is None else max(hi, smax)
    m = (hi - lo) * pad_frac
    return lo - m, hi + m


def legend_below(n_panels, n_entries, cols=None):
    """Legend style string placing a single, centred legend BELOW the plot(s),
    so it never overlaps the (near-flat, high) curves. Centred under the whole
    figure for multi-panel groupplots. `cols` forces a column count (else auto)."""
    x = 0.5 if n_panels == 1 else (n_panels + (n_panels - 1) * 0.15) / 2   # group centre
    if cols is None:
        cols = -1 if n_entries <= 4 else 3       # one row, else wrap to 3 columns
    # -0.22 (axis fraction) + yshift clears the x-label while keeping the legend close.
    return (f"legend style={{at={{({x},-0.22)}}, anchor=north, yshift=-16pt, "
            f"legend columns={cols}, /tikz/every even column/.append "
            f"style={{column sep=6pt}}}}")


def line_figure(out, panels, keys, x, xlabel, ylabel, caption, label,
                limits="", registry=S.SERIES, key_order=None, legend_cols=None,
                share_y=False, xtick=None, ytick=None):
    """Groupplot, one panel per (title, dat-stem[, xcol, xlabel]); one \\addplot
    per key using its registry style; legend (registry labels) in first panel.
    x/xlabel are the defaults; a panel may override them (panels with different
    x-axes, e.g. horizon vs. dropout). `share_y` gives all panels one common
    y-scale (for comparable same-metric panels)."""
    n = len(panels)
    if share_y and not limits:                       # one y-scale across panels
        lo, hi = _shared_ylim([p[1] for p in panels], key_order or keys)
        limits = f"ymin={lo:.1f}, ymax={hi:.1f}"
    L = [r"% AUTO-GENERATED by scripts/paper/build_latex.py",
         r"\begin{figure}[htbp]", r"  \centering", r"  \begin{tikzpicture}",
         f"  \\begin{{groupplot}}[group style={{group size={n} by 1, "
         f"horizontal sep=1.15cm}}, paperaxis, ylabel={{{ylabel}}}, {limits}]"]
    for i, p in enumerate(panels):
        title, stem = p[0], p[1]
        px = p[2] if len(p) > 2 else x
        pxl = p[3] if len(p) > 3 else xlabel
        present = _present(stem, keys)
        if key_order:                                    # explicit legend/plot order
            present = [k for k in key_order if k in present]
        xt = xtick if xtick is not None else ("1,2,3,4,5,6" if px == "H" else None)
        opt = (f"title={{{title}}}, xlabel={{{pxl}}}"
               + (f", xtick={{{xt}}}" if xt else "")
               + (f", ytick={{{ytick}}}" if ytick else "")
               + ("" if i == 0 else ", ylabel={}"))
        if i == 0:
            opt += ", " + legend_below(n, len(present), legend_cols)
        L.append(f"    \\nextgroupplot[{opt}]")
        for k in present:
            L.append(f"      \\addplot[{k}] table[x={px}, y={k}]"
                     f"{{\\datpath {stem}.dat}};")
        if i == 0:
            labels = ", ".join(registry[k]["label"] for k in present)
            L.append(f"      \\legend{{{labels}}}")
    L += [r"  \end{groupplot}", r"  \end{tikzpicture}",
          f"  \\caption{{{caption}}}", f"  \\label{{{label}}}", r"\end{figure}"]
    (FIGDIR / out).write_text("\n".join(L) + "\n")


def consistency_figure():
    """Scatter: temporal flip-rate vs balanced accuracy, one styled point/method."""
    df = pd.read_csv(FIG / "paper_consistency.csv")
    k = S.csv_to_key(S.SERIES)
    L = [r"% AUTO-GENERATED by scripts/paper/build_latex.py",
         r"\begin{figure}[htbp]", r"  \centering", r"  \begin{tikzpicture}",
         r"  \begin{axis}[paperaxis, width=0.62\linewidth, height=5cm,"
         r" xlabel={label flip-rate (lower better)}, ylabel={balanced accuracy (\%)}, "
         + legend_below(1, len(df)) + "]"]
    for _, r in df.iterrows():
        key = k.get(r.method, "floor")
        L.append(f"    \\addplot[{key}, only marks, mark size=3pt] coordinates "
                 f"{{({r.flip_rate:.4f},{r.bal_acc:.2f})}};")
        L.append(f"    \\addlegendentry{{{S.SERIES[key]['label']}}}")
    L += [r"  \end{axis}", r"  \end{tikzpicture}",
          r"  \caption{Temporal consistency in terms of flip-rate versus accuracy on "
          r"clean test data. All methods use the same compact feature set containing~16 "
          r"observations and operate on a window length of~$w=0.4$\,s.}",
          r"  \label{fig:consistency}", r"\end{figure}"]
    (FIGDIR / "fig_consistency.tex").write_text("\n".join(L) + "\n")


MODEL_ORDER = ("gmm", "gbm")                # GMM before GBM, consistent across all plots
CAL_STY = [("raw", "refGray", "o", "raw belief"),
           ("isotonic", "viridisBlue", "triangle*", "isotonic"),
           ("beta", "viridisGreen", "diamond*", "beta"),
           ("va", "matchingRed", "square*", "Venn--ABERS")]


def calibration_figure():
    """Grouped bars: ECE(P(change)) per emission -- raw vs the three calibrators."""
    df = pd.read_csv(FIG / "paper_calibration.csv")
    order = [m for m in MODEL_ORDER if m in set(df.model)]
    present = set(df.method)
    models = [m.upper() for m in order]
    sty = [(mth, c, l) for mth, c, _, l in CAL_STY if mth in present]
    L = [r"% AUTO-GENERATED by scripts/paper/build_latex.py",
         r"\begin{figure}[htbp]", r"  \centering", r"  \begin{tikzpicture}",
         r"  \begin{axis}[paperaxis, width=0.5\linewidth, height=5cm,"
         r" ybar, bar width=6pt, ymin=0, enlarge x limits=0.5,"
         r" ylabel={ECE $\mathbb{P}[\text{change}]$},"
         f" symbolic x coords={{{','.join(models)}}}, xtick=data,"
         r" legend style={at={(0.5,-0.16)}, anchor=north, legend columns=-1,"
         r" /tikz/every even column/.append style={column sep=6pt}}]"]
    for meth, color, lab in sty:
        sub = df[df.method == meth].set_index("model").reindex(order)
        coords = " ".join(f"({m.upper()},{sub.loc[m, 'ece_pc']:.3f})" for m in order)
        L.append(f"    \\addplot[fill={color}, draw={color}] coordinates {{{coords}}};")
        L.append(f"    \\addlegendentry{{{lab}}}")
    L += [r"  \end{axis}", r"  \end{tikzpicture}",
          r"  \caption{Calibration error of the filtered belief comparing the raw belief "
          r"to the three calibrators (isotonic regression, beta calibration, and "
          r"Venn--ABERS) for the binary probability~$\mathbb{P}[\text{change}]$.}",
          r"  \label{fig:calibration}", r"\end{figure}"]
    (FIGDIR / "fig_calibration.tex").write_text("\n".join(L) + "\n")


def reliability_dats():
    """paper_calibration_reliability.csv -> one (pred, obs) .dat per model+method."""
    df = pd.read_csv(FIG / "paper_calibration_reliability.csv")
    for (model, meth), g in df.groupby(["model", "method"]):
        g[["pred", "obs"]].round(4).to_csv(
            DAT / f"reliability_{model}_{meth}.dat", sep=" ", index=False)
    return sorted(df.model.unique())


def reliability_figure():
    """Reliability diagram per emission: observed frequency vs predicted P(change),
    raw belief vs Venn-ABERS, against the diagonal (the canonical calibration view)."""
    present = set(pd.read_csv(FIG / "paper_calibration.csv").model)
    models = [m for m in MODEL_ORDER if m in present]
    L = [r"% AUTO-GENERATED by scripts/paper/build_latex.py",
         r"\begin{figure}[htbp]", r"  \centering", r"  \begin{tikzpicture}",
         f"  \\begin{{groupplot}}[group style={{group size={len(models)} by 1, "
         r"horizontal sep=1.9cm}, paperaxis, width=0.4\linewidth,"
         r" xlabel={predicted $\mathbb{P}[\text{change}]$}, ylabel={observed frequency},"
         r" xmin=0, xmax=1, ymin=0, ymax=1]"]
    for i, m in enumerate(models):
        opt = f"title={{{m.upper()}}}" + ("" if i == 0 else ", ylabel={}")
        if i == 0:
            opt += ", " + legend_below(len(models), len(CAL_STY))
        L.append(f"    \\nextgroupplot[{opt}]")
        L.append(r"      \addplot[black!45, dashed, forget plot] coordinates {(0,0) (1,1)};")
        for meth, color, mark, _ in CAL_STY:
            if (DAT / f"reliability_{m}_{meth}.dat").exists():
                L.append(f"      \\addplot[color={color}, mark={mark}] table[x=pred, y=obs]"
                         f"{{\\datpath reliability_{m}_{meth}.dat}};")
        if i == 0:
            L.append(r"      \legend{" + ", ".join(l for _, _, _, l in CAL_STY) + "}")
    L += [r"  \end{groupplot}", r"  \end{tikzpicture}",
          r"  \caption{Reliability of the filtered belief's change probability for~GMM "
          r"and~GBM in terms of observed lane-change frequency versus predicted~"
          r"$\mathbb{P}[\text{change}]$ for the raw belief and calibrated probabilities "
          r"using isotonic regression, beta calibration, and Venn--ABERS. Bins are "
          r"chosen as \emph{equal-mass} (10~quantiles), such that each marker represents "
          r"the same number of test cases.}",
          r"  \label{fig:reliability}", r"\end{figure}"]
    (FIGDIR / "fig_reliability.tex").write_text("\n".join(L) + "\n")


def calibration_table():
    """T4: raw vs isotonic / beta / Venn-ABERS -- accuracy, ECE (pc & cw), VA width."""
    df = pd.read_csv(FIG / "paper_calibration.csv")
    lbl = {"raw": "raw", "isotonic": "isotonic", "beta": "beta", "va": "Venn--ABERS"}
    rows = []
    for model in [m for m in MODEL_ORDER if m in set(df.model)]:
        sub = df[df.model == model].set_index("method")
        first = True
        for meth in ("raw", "isotonic", "beta", "va"):
            if meth not in sub.index:
                continue
            r = sub.loc[meth]
            wtxt = f"{r.va_width:.3f}" if (meth == "va" and pd.notna(r.va_width)) else "--"
            rows.append([model.upper() if first else "", lbl[meth], f"{r.acc:.1f}",
                         f"{r.ece_pc:.3f}", f"{r.ece_cw:.3f}", wtxt])
            first = False
    txt = _booktabs(
        ["Model", "Calibration", r"$\mathrm{bAcc}$", r"$\mathrm{ECE}_\mathrm{pc}$",
         r"$\mathrm{ECE}_\mathrm{cw}$", r"$\mathrm{VAw}_\mathrm{pc}$"],
        rows, "llcccc",
        "Belief calibration results (accuracy, expected calibration error, and "
        "Venn--ABERS interval width) for the raw beliefs compared to isotonic "
        "regression, beta calibration, and Venn--ABERS.", "tab:calibration")
    (TAB / "t4_calibration.tex").write_text(txt)


def lead_figure():
    """Anticipation lead-time curves (one fixed model, 5%% keep-lane FA): recall of
    true lane changes vs. required minimum lead d, under first-touch vs. sustained
    commitment; per-frame GBM vs. filter-GBM."""
    line_figure("fig_anticipation.tex",
                [("first touch", "lead_firsttouch", "d", r"required minimum lead $d$ (s)"),
                 ("sustained commitment", "lead_sustained", "d",
                  r"required minimum lead $d$ (s)")],
                ["perFrameGBM", "filterGBM", "stackedGBM"], "d",
                r"required minimum lead $d$ (s)", r"lane-change recall (\%)",
                "Detection versus anticipation capabilities of the~per-frame~GBM and the~"
                "filter-GBM models: recall of true lane changes when the correct side "
                "must be flagged at least~$d$\\,s before the crossing. The models were "
                "trained at~$h=6$\\,s and evaluated on clean data. \\emph{Left}: "
                "first-touch (the score needs to cross the threshold only once). "
                "\\emph{Right}: sustained commitment (the correct side must stay above "
                "the threshold through the crossing).",
                "fig:anticipation", share_y=True,
                xtick="0,1,2,3,4,5,6", ytick="0,25,50,75,100")


def _window_labels():
    """Ordered filter-window values (finite asc, inf last) as pgfplots tick labels."""
    ws = sorted(pd.read_csv(FIG / "paper_window.csv").w.unique())
    return ws, [("$\\infty$" if not np.isfinite(w) else f"{w:g}") for w in ws]


def window_dats():
    """paper_window.csv (long: emission, w, {acc,flip,recall}) -> one .dat per metric,
    on an evenly-spaced index axis (so the non-uniform w grid + inf plot cleanly)."""
    df = pd.read_csv(FIG / "paper_window.csv")
    ws, _ = _window_labels()
    k = S.csv_to_key(S.SERIES)
    made = {}
    for metric in ("acc", "flip", "recall"):
        piv = df.pivot_table(index="w", columns="emission", values=metric).reindex(ws)
        cols = sorted((c for c in piv.columns if c in k), key=lambda c: S.order_of(k[c]))
        piv = piv[cols].rename(columns={c: k[c] for c in cols}).round(4)
        piv.insert(0, "idx", range(len(piv)))
        piv.to_csv(DAT / f"window_{metric}.dat", sep=" ", index=False, na_rep="nan")
        made[metric] = list(piv.columns)
    return made


def window_figure():
    """Filter-window sweep: 3 panels (accuracy / flip-rate / sustained recall@1s)
    vs w (incl. w=inf), each on its own y-scale; filter-GMM vs filter-GBM."""
    panels = [("accuracy", "window_acc", r"balanced accuracy (\%)"),
              ("temporal consistency", "window_flip", r"flip-rate (\%)"),
              ("anticipation", "window_recall", r"recall@1\,s (\%)")]
    keys = _present("window_acc", ["filterGMM", "filterGBM"])
    ws, labels = _window_labels()
    xtick = ",".join(str(i) for i in range(len(ws)))
    L = [r"% AUTO-GENERATED by scripts/paper/build_latex.py",
         r"\begin{figure}[htbp]", r"  \centering", r"  \begin{tikzpicture}",
         r"  \begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.3cm},"
         r" paperaxis, width=0.29\linewidth, xlabel={filter window $w$ (s)},"
         f" xtick={{{xtick}}}, xticklabels={{{','.join(labels)}}},"
         r" x tick label style={font=\scriptsize}]"]
    for i, (title, stem, ylab) in enumerate(panels):
        opt = f"title={{{title}}}, ylabel={{{ylab}}}"
        if i == 0:
            opt += ", " + legend_below(3, len(keys))
        L.append(f"    \\nextgroupplot[{opt}]")
        for kk in keys:
            L.append(f"      \\addplot[{kk}] table[x=idx, y={kk}]{{\\datpath {stem}.dat}};")
        if i == 0:
            L.append("      \\legend{" + ", ".join(S.SERIES[kk]["label"] for kk in keys) + "}")
    L += [r"  \end{groupplot}", r"  \end{tikzpicture}",
          r"  \caption{Recursive Bayesian filter performance under different filter "
          r"window lengths~$w$, evaluated on clean test data. The rightmost plot shows "
          r"the sustained recall for a required lead time of~$d=1$\,s.}",
          r"  \label{fig:window}", r"\end{figure}"]
    (FIGDIR / "fig_window.tex").write_text("\n".join(L) + "\n")


def window_dropout_dats():
    """paper_window_dropout.csv (w + one col per regime) -> window_dropout.dat on an
    evenly-spaced index axis (so the non-uniform w grid + inf plot cleanly)."""
    df = pd.read_csv(FIG / "paper_window_dropout.csv")
    ws = sorted(df.w.unique())                                   # inf sorts last
    regimes = [r for r in ("clean", "neighbour", "blackout") if r in df.columns]
    piv = df.set_index("w").reindex(ws)[regimes].round(4)
    piv.insert(0, "idx", range(len(piv)))
    piv.to_csv(DAT / "window_dropout.dat", sep=" ", index=False, na_rep="nan")
    return regimes


def window_dropout_figure():
    """Filter window under occlusion (GMM-marg): balanced accuracy vs w for three
    regimes -- clean, high neighbour dropout, full blackout. Window only matters in
    the blackout regime (a genuine gap the transition dynamics must bridge)."""
    styles = [("clean", "viridisViolet", "*", "clean"),
              ("neighbour", "viridisBlue", "square*", r"neighbor dropout ($\rho{=}0.8$)"),
              ("blackout", "matchingRed", "diamond*", r"full blackout ($\rho{=}0.5$)")]
    have = set(_dat_cols("window_dropout"))
    present = [s for s in styles if s[0] in have]
    ws = sorted(pd.read_csv(FIG / "paper_window_dropout.csv").w.unique())
    labels = ["$\\infty$" if not np.isfinite(w) else f"{w:g}" for w in ws]
    xtick = ",".join(str(i) for i in range(len(ws)))
    L = [r"% AUTO-GENERATED by scripts/paper/build_latex.py",
         r"\begin{figure}[htbp]", r"  \centering", r"  \begin{tikzpicture}",
         r"  \begin{axis}[paperaxis, width=0.62\linewidth, height=5cm,"
         r" xlabel={filter window $w$ (s)}, ylabel={balanced accuracy (\%)},"
         f" xtick={{{xtick}}}, xticklabels={{{','.join(labels)}}}, "
         + legend_below(1, len(present)) + "]"]
    for key, color, mark, lbl in present:
        L.append(f"    \\addplot[color={color}, solid, mark={mark}] table[x=idx, y={key}]"
                 f"{{\\datpath window_dropout.dat}};")
        L.append(f"    \\addlegendentry{{{lbl}}}")
    L += [r"  \end{axis}", r"  \end{tikzpicture}",
          r"  \caption{Filter window under occlusion for the~GMM-marg model under bursty "
          r"observation dropout. Besides pure neighbor dropout, the plot also includes "
          r"results for full blackout in which the kinematic features have been removed "
          r"as well.}",
          r"  \label{fig:windowdropout}", r"\end{figure}"]
    (FIGDIR / "fig_window_dropout.tex").write_text("\n".join(L) + "\n")


def train_dropout_figure():
    """Train-dropout figure with a regime-grouped legend (5 columns, 2 rows): the
    first column labels the training regime (clean / augmented); GMM-marg sits in
    the `clean` row (marginalisation is clean-trained), with a blank beneath it in
    the augmented row. Data plots use `forget plot` so the legend is built
    explicitly in grid order."""
    panels = [("i.i.d.\\ dropout", "train_dropout_iid"),
              ("bursty dropout", "train_dropout_bursty")]
    data = ["gmmMarg", "gbmSentClean", "gbmMeanClean", "gbmLOCFClean",
            "gbmSentAug", "gbmMeanAug", "gbmLOCFAug"]
    # legend grid, filled row-major into 5 columns (col 1 = regime label)
    grid = [("empty legend", "clean"), ("gmmMarg, dashed", "GMM-marg"),
            ("gbmSentClean", "GBM-sentinel"), ("gbmMeanClean", "GBM-mean"),
            ("gbmLOCFClean", "GBM-LOCF"),
            ("empty legend", "augmented"), ("empty legend", ""),
            ("gbmSentAug", "GBM-sentinel"), ("gbmMeanAug", "GBM-mean"),
            ("gbmLOCFAug", "GBM-LOCF")]
    lo, hi = _shared_ylim([p[1] for p in panels], data)     # one y-scale across panels
    L = [r"% AUTO-GENERATED by scripts/paper/build_latex.py",
         r"\begin{figure}[htbp]", r"  \centering", r"  \begin{tikzpicture}",
         r"  \begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.15cm},"
         f" paperaxis, ylabel={{balanced accuracy (\\%)}}, ymin={lo:.1f}, ymax={hi:.1f}]"]
    for i, (title, stem) in enumerate(panels):
        present = [k for k in data if k in _dat_cols(stem)]
        opt = "title={" + title + "}, xlabel={neighbour dropout $\\rho$}"
        if i > 0:
            opt += ", ylabel={}"
        if i == 0:
            opt += (", legend columns=5, legend cell align=left,"
                    " legend style={at={(1.08,-0.22)}, anchor=north, yshift=-16pt,"
                    " /tikz/every even column/.append style={column sep=5pt}}")
        L.append("    \\nextgroupplot[" + opt + "]")
        for kk in present:
            extra = ", dashed" if kk == "gmmMarg" else ""   # GMM-marg is clean-trained -> dashed
            L.append("      \\addplot[" + kk + extra + ", forget plot] table[x=rho, y="
                     + kk + "]{\\datpath " + stem + ".dat};")
        if i == 0:
            for style, text in grid:
                L.append("      \\addlegendimage{" + style + "}\\addlegendentry{"
                         + text + "}")
    L += [r"  \end{groupplot}", r"  \end{tikzpicture}",
          r"  \caption{Comparison of different methods trained on clean and augmented "
          r"training data.}",
          r"  \label{fig:traindropout}", r"\end{figure}"]
    (FIGDIR / "fig_train_dropout.tex").write_text("\n".join(L) + "\n")


def build_figures():
    # curated set for the robustness pair (each a distinct role): our marginalisation,
    # naive fill in the SAME generative model, all three discriminative imputers, and
    # the kinematics-only reference. floor (chance) omitted -- it compresses the ~90%%
    # band so differences vanish; the full 9-method set stays in Table 2.
    # full imputation matrix: {GMM,GBM} x {sentinel,mean,LOCF} + GMM-marg + GMM-kin.
    plot_methods = ["gmmMarg", "gmmSent", "gmmMean", "gmmLOCF", "gmmKin",
                    "gbmSent", "gbmMean", "gbmLOCF"]
    # legend order (row-major, 4 cols): GMM row then GBM row, so each imputer's GMM
    # and GBM versions align vertically (sentinel/mean/LOCF in cols 2-4); col 1 holds
    # the GMM specials (marg above kin).
    rob_order = ["gmmMarg", "gmmSent", "gmmMean", "gmmLOCF",
                 "gmmKin", "gbmSent", "gbmMean", "gbmLOCF"]
    line_figure("fig_robustness_dropout.tex",
                [("i.i.d.\\ dropout", "robustness_dropout_iid"),
                 ("bursty dropout", "robustness_dropout_bursty")],
                plot_methods, "rho", r"neighbour dropout $\rho$",
                r"balanced accuracy (\%)",
                "Robustness to partial neighbor dropout at fixed prediction "
                "horizon~$h=4$\\,s.",
                "fig:robustness", key_order=rob_order, legend_cols=4, share_y=True)
    line_figure("fig_robustness_horizon.tex",
                [("i.i.d.\\ dropout", "robustness_horizon_iid"),
                 ("bursty dropout", "robustness_horizon_bursty")],
                plot_methods, "H", r"prediction horizon $h$ (s)",
                r"balanced accuracy (\%)",
                "Balanced accuracy versus prediction horizon at fixed dropout "
                "rate~$\\rho=0.6$.",
                "fig:robhorizon", key_order=rob_order, legend_cols=4, share_y=True)
    line_figure("fig_scope_horizon.tex",
                [("GMM", "scope_horizon_gmm"), ("GBM", "scope_horizon_gbm")],
                list(S.SCOPES), "H", r"prediction horizon $h$ (s)",
                r"balanced accuracy (\%)",
                "Balanced accuracy across different prediction horizons for~GMM- and~"
                "GBM-based methods using different feature scopes.",
                "fig:scope", registry=S.SCOPES, share_y=True)
    train_dropout_figure()
    line_figure("fig_baselines.tex",
                [("clean test data versus horizon", "baselines_clean", "H",
                  r"prediction horizon $h$ (s)"),
                 (f"i.i.d.\\ dropout ($h={REF_H}$\\,s)", "baselines_dropout", "rho",
                  r"neighbor dropout $\rho$")],
                ["filterGMM", "filterGBM", "perFrameGBM", "rule", "stackShort", "stackLong",
                 "filterGmmIid", "filterGbmIid", "perFrameGbmIid", "stackIid"],
                "H", r"prediction horizon $h$ (s)", r"balanced accuracy (\%)",
                "Recursive-filter methods (filter-GMM and filter-GBM) versus the external "
                "baselines (lateral-velocity threshold, per-frame GBM, and stacked-GBM using "
                "different window lengths) in terms of balanced accuracy on clean data (left) "
                "and under i.i.d.\\ neighbor dropout (right).",
                "fig:baselines",
                key_order=["filterGMM", "filterGBM", "perFrameGBM", "rule",
                           "stackShort", "stackLong", "filterGmmIid", "filterGbmIid",
                           "perFrameGbmIid", "stackIid"])
    consistency_figure(); calibration_figure(); lead_figure()
    if (DAT / "window_acc.dat").exists():
        window_figure()
    if (DAT / "window_dropout.dat").exists():
        window_dropout_figure()
    if (FIG / "paper_calibration_reliability.csv").exists():
        reliability_figure()


def write_preview():
    figs = ["fig_scope_horizon", "fig_robustness_dropout",
            "fig_robustness_horizon", "fig_train_dropout",
            "fig_baselines", "fig_consistency", "fig_window", "fig_window_dropout",
            "fig_calibration", "fig_reliability", "fig_anticipation"]
    figs = [f for f in figs if (FIGDIR / f"{f}.tex").exists()]     # skip not-yet-built
    tabs = [t for t in ["t1_benchmark", "t2_robustness", "t4_calibration", "t3_runtime"]
            if (TAB / f"{t}.tex").exists()]
    L = [r"\documentclass[11pt]{article}",
         r"\usepackage[margin=2cm]{geometry}",
         r"\usepackage{pgfplots,booktabs,amsmath}",
         r"\usepgfplotslibrary{groupplots}",
         r"\pgfplotsset{compat=1.18}",
         r"% resolve paths relative to this file's directory (figures/tex/)",
         r"\newcommand{\datpath}{dat/}",
         r"\input{series.tex}",
         r"\input{pgfstyle.tex}",
         r"\begin{document}",
         r"\section*{Paper figure \& table preview}",
         r"\emph{Auto-generated from the 16-feature / 1--6\,s experiment run "
         r"(consistency check passed). Regenerate with \texttt{build\_latex.py} "
         r"after any re-run.}", ""]
    for f in figs:
        L.append(f"\\input{{fig/{f}.tex}}")
    for t in tabs:
        L.append(f"\\input{{tables/{t}.tex}}")
    L += [r"\end{document}"]
    (FIG / "tex" / "preview.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    S.emit_series_tex()
    S.emit_pgfstyle_tex()
    made = {}
    made.update(wide("paper_robustness_dropout.csv", "rho", "robustness_dropout", "type"))
    made.update(wide("paper_robustness_horizon.csv", "H", "robustness_horizon", "type"))
    made.update(wide("paper_train_dropout.csv", "rho", "train_dropout", "type"))
    made.update(wide("paper_baselines_clean.csv", "H", "baselines_clean"))
    made.update(wide("paper_baselines_dropout.csv", "rho", "baselines_dropout"))
    scope_cells, scope_keys = scope_dats()
    lead_h = lead_dats()
    if (FIG / "paper_window.csv").exists():
        window_dats()
    if (FIG / "paper_window_dropout.csv").exists():
        window_dropout_dats()
    if (FIG / "paper_calibration_reliability.csv").exists():
        reliability_dats()
    table_benchmark(); table_robustness(); table_runtime()
    if (FIG / "paper_calibration.csv").exists():
        calibration_table()
    build_figures(); write_preview()

    print("wrote .dat files:")
    for stem, keys in sorted(made.items()):
        print(f"  {stem}.dat: {keys}")
    print(f"  scope_horizon_{{gmm,gbm}}.dat scopes: {scope_keys}")
    print(f"  lead dats: {list(lead_h)}")
    print("wrote tables: t1_benchmark.tex t2_robustness.tex t3_runtime.tex")
    print("(consistency & calibration figures are generated in preview.tex)")
