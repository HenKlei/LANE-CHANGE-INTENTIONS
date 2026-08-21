```
# This file is part of the paper:
#
#    "Robust lane-change intention anticipation under uncertainty
#          based on a recursive Bayesian filtering approach"
#
#    https://github.com/HenKlei/LANE-CHANGE-INTENTIONS.git
#
# Copyright 2026 all developers. All rights reserved.
# License: BSD-3-Clause (http://opensource.org/licenses/BSD-3-Clause)
# Authors: Dilara Kılınç, Hendrik Kleikamp, Bruno Viti
```

# Robust lane-change intention anticipation under uncertainty based on a recursive Bayesian filtering approach

Code accompanying the paper on lane-change intention prediction with a **recursive
Bayesian intention filter**. A per-frame classifier (a generative per-class **GMM**
or a discriminative **GBM** via the scaled-likelihood trick) produces an emission
that a bounded-window Bayes filter integrates over the intention state
{keep, left, right}, using a data-estimated transition matrix. The experiments
evaluate accuracy vs. horizon, robustness to neighbour dropout (marginalisation vs.
imputation), temporal consistency, calibration, and anticipation lead time.

---

## 1. Dataset (obtain separately — not included)

Experiments use the **highD** dataset. It is **licensed** (RWTH Aachen / levelXData)
and is **neither shipped in this repository nor downloaded by any script** — doing
so would violate its usage terms. Obtain it yourself, accept the agreement, and
place the raw recordings locally:

```
data/raw_data/<rec>/<rec>_tracks.csv
data/raw_data/<rec>/<rec>_tracksMeta.csv     # rec = 01, 02, ...
```

`data/` is git-ignored, so nothing from the dataset ever enters version control.

## 2. Environment

```
python3 -m venv venv
./venv/bin/pip install -r requirements.txt      # Python 3.12; numpy/pandas/scipy/scikit-learn/matplotlib/tqdm
```

All commands below are run from the project root using `./venv/bin/python`.

## 3. Data preparation (raw highD → model table)

The paper scripts consume a single consolidated table,
`data/processed_data/model_table.csv`. Build it in three stages:

| stage | command | output |
|---|---|---|
| 1. labelled ego features | `./venv/bin/python scripts/build_features.py` | `data/processed_data/final_features.csv` |
| 1b. 8-neighbour surround  | `./venv/bin/python scripts/build_neighbors.py` | `data/processed_data/neighbor_features.csv` |
| 2. join into model table  | `./venv/bin/python scripts/build_model_table.py` | `data/processed_data/model_table.csv` |

Stage 1 selects, among recordings 01–20, the ten with the most lane changes and emits
per-frame ego kinematics + labels. Stage 1b reads the same recordings and, for every
frame, extracts the eight surrounding-vehicle slots from highD's native surround-ID
columns — per slot the centre-to-centre longitudinal gap (Δx), relative speed (Δv), and
a present flag (absent → NaN). Stage 2 adds the horizon-band intention labels and
inner-joins the two tables.

## 4. Reproducing the paper results

Each experiment script reads `model_table.csv` and writes its results (CSV, and a
quick-look PNG) into `figures/`. Then a consistency check and the LaTeX builder turn
those CSVs into the paper's tables/figures:

```
for s in scope robustness runtime calibration consistency anticipation \
         window window_dropout train_dropout baselines; do
    ./venv/bin/python scripts/paper/paper_$s.py
done
./venv/bin/python scripts/paper/check_consistency.py   # asserts shared anchor numbers agree
./venv/bin/python scripts/paper/build_latex.py         # writes figures/tex/{tables,fig,dat}/*.tex
```

The scripts are independent (each rebuilds the shared context) and may be run in any
order; `build_latex.py` must run last. `check_consistency.py` verifies that any
method appearing in two experiments under the same conditions produced the same
number.

### Script → figure/table map

| script | produces | paper element |
|---|---|---|
| `paper_scope.py`         | `scope_horizon.csv`                                   | **Table 1** (benchmark vs. horizon), Fig. `scope` |
| `paper_robustness.py`    | `paper_robustness_{dropout,horizon,tables}.csv`       | **Table 2** (robustness), Fig. `robustness`, Fig. `robhorizon` |
| `paper_runtime.py`       | `paper_runtime.csv`                                   | **Table 3** (runtime) |
| `paper_calibration.py`   | `paper_calibration.csv`, `..._reliability.csv`        | **Table 4** (calibration), Fig. `calibration`, Fig. `reliability` |
| `paper_consistency.py`   | `paper_consistency.csv`                                | Fig. `consistency` (flip-rate vs. accuracy) |
| `paper_anticipation.py`  | `lead_sweep.csv`                                       | Fig. `anticipation` (recall vs. required lead) |
| `paper_window.py`        | `paper_window.csv`                                     | Fig. `window` (filter window, clean) |
| `paper_window_dropout.py`| `paper_window_dropout.csv`                            | Fig. `windowdropout` (window under occlusion) |
| `paper_train_dropout.py` | `paper_train_dropout.csv`                             | Fig. `traindropout` (train-time dropout augmentation) |
| `paper_baselines.py`     | `paper_baselines_{clean,dropout}.csv`                 | Fig. `baselines` (external baselines vs. filter) |

Support: `series.py` writes the shared pgfplots styles; `build_latex.py` assembles
everything under `figures/tex/`.

### Runtime

Measured wall-clock for a full rebuild on a single machine, at each script's default
`CONFIG` (the discriminative GBM is dropout-augmented and the GMM uses 3 components,
so training dominates the heavier scripts). The scripts are independent and may run in
any order; `check_consistency.py` and `build_latex.py` run last.

| script | time | | script | time |
|---|--:|---|---|--:|
| `window_dropout` | ~45 s | | `window` | ~6 min |
| `consistency` | ~1 min | | `baselines` | ~14 min |
| `calibration` | ~1 min | | `train_dropout` | ~35 min |
| `anticipation` | ~1.5 min | | `robustness` | ~74 min |
| `runtime` | ~1.5 min | | `check_consistency` + `build_latex` | <1 min |
| `scope` | ~1.5 min | | | |

A full experiment rebuild is **about 2.3 hours**, dominated by the two dropout sweeps
(`robustness`, `train_dropout`); data preparation (§3) adds roughly 15–20 min. Times
scale with the horizons, dropout rates, and seeds in each script's `CONFIG` block and
with the available CPU cores.

## 5. Repository layout

```
src/                 core library
  data_loader.py       read raw highD tracks/meta
  labeling.py          per-track manoeuvre labels
  features.py          raw → labelled ego-feature table (stage 1)
  anticipation.py      horizon-band labels + transition-matrix estimation
  preprocessing.py     neighbour-slot definitions, imputation helpers
  intention_filter.py  feature scopes, GBM/GMM emission, scaled-likelihood, Bayes filter
  feature_reduction.py generative per-class GMM (+ analytic marginalisation)
  calibration.py       Venn-ABERS / isotonic / beta (shared one-vs-rest wrapper)
  intention_eval.py    metrics + evaluation-instant sampling
  occlusion.py         dropout models (iid / bursty) and imputers
  experiment.py        shared harness (context load, splits, training, GBM params)
scripts/
  build_features.py    stage 1   (raw highD → final_features.csv)
  build_neighbors.py   stage 1b  (raw highD → neighbor_features.csv, 8-neighbour surround)
  build_model_table.py stage 2   (→ model_table.csv)
  paper/               experiment scripts + build_latex.py (see §4)
```

## Notes

- **Model configuration** is centralised in `src/experiment.py` (`GBM_PARAMS`, FPS);
  the generative GMM uses **3 components per class** (set in each paper script).

## License

The code in this repository is released under the **BSD 3-Clause License** (see
[`LICENSE`](LICENSE)). The **highD** dataset is licensed separately by its providers
and is not covered by this license — obtain it under its own terms (see §1).
