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
data/raw_data/<rec>/<rec>_recordingMeta.csv  # only needed by paper_dataset.py
```

`data/` is git-ignored, so nothing from the dataset ever enters version control.

The official highD release ships all files flat in one folder
(`highD-dataset-v1.0/data/<rec>_tracks.csv`, ...). Instead of copying, the expected
layout can be created with symbolic links:

```
SRC=/path/to/highD-dataset-v1.0/data
for i in $(seq -w 1 60); do
    mkdir -p data/raw_data/$i
    for f in tracks tracksMeta recordingMeta; do ln -sf $SRC/${i}_$f.csv data/raw_data/$i/${i}_$f.csv; done
done
```

`paper_dataset.py` (see §4) reads all recordings found under `data/raw_data/` to report
the composition of the full dataset; all other scripts only need the selected ones.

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
for s in dataset scope robustness runtime calibration consistency anticipation \
         window window_dropout train_dropout baselines \
         ttm window_horizon neighbour_info failures; do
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

Table files are written to `figures/tex/tables/`; the paper element is given by its
LaTeX label, since table numbers depend on the manuscript version.

| script | produces | paper element |
|---|---|---|
| `paper_dataset.py`       | `paper_dataset.csv`, `paper_dataset_onset.csv`        | `tab:dataset` (`t8_dataset.tex`) and the numbers in the text on the data composition and on the onset of the lateral motion |
| `paper_scope.py`         | `scope_horizon.csv`                                   | `tab:benchmark` (`t1_benchmark.tex`, comparison with TN2, per-frame and filter), Fig. `scope` |
| `paper_robustness.py`    | `paper_robustness_{dropout,horizon,tables}.csv`       | `tab:robustness` (`t2_robustness.tex`), Fig. `robustness`, Fig. `robhorizon` |
| `paper_runtime.py`       | `paper_runtime.csv`                                   | `tab:runtime` (`t3_runtime.tex`) |
| `paper_calibration.py`   | `paper_calibration.csv`, `..._reliability.csv`        | `tab:calibration` (`t4_calibration.tex`), Fig. `calibration`, Fig. `reliability` |
| `paper_consistency.py`   | `paper_consistency.csv`                                | Fig. `consistency` (flip-rate vs. accuracy) |
| `paper_anticipation.py`  | `lead_sweep.csv`                                       | Fig. `anticipation` (recall vs. required lead) |
| `paper_window.py`        | `paper_window.csv`                                     | Fig. `window` (filter window, clean) |
| `paper_window_dropout.py`| `paper_window_dropout.csv`                            | Fig. `windowdropout` (window under occlusion) |
| `paper_train_dropout.py` | `paper_train_dropout.csv`                             | Fig. `traindropout` (train-time dropout augmentation) |
| `paper_baselines.py`     | `paper_baselines_{clean,dropout}.csv`                 | Fig. `baselines` (external baselines vs. filter) |
| `paper_ttm.py`           | `paper_ttm_{crossing,onset,commit}.csv`               | `tab:ttm-crossing` (`t5_ttm_crossing.tex`), `tab:ttm-onset` (`t6_ttm_onset.tex`): recall vs. time to the lane change and vs. onset of the lateral motion |
| `paper_window_horizon.py`| `paper_window_horizon.csv`                             | Fig. `window-horizon` (`fig_window_horizon.tex`, data `window_horizon_{gbm,gmm}.dat`): heat maps of the joint influence of filter window *w* and horizon *h* |
| `paper_neighbour_info.py`| `paper_neighbour_info.csv`                             | `tab:neighbour-info` (`t7_neighbour_info.tex`): kinematics only / full / partial / all neighbours dropped |
| `paper_failures.py`      | `paper_failures_instants.csv`                          | `tab:failures` (`t9_failures.tex`): analysis of prediction errors |

The last four scripts and `paper_dataset.py` were added during the first review round.
The onset of the lateral motion is computed by `src.anticipation.lateral_onset`; the
revision scripts use the vectorised filter `src.intention_filter.windowed_beliefs`,
which is numerically identical to the per-frame loop (`belief_at`) of the original
scripts. The `h = 4 s` row of `paper_window_horizon.csv` reproduces `paper_window.csv`.

Support: `series.py` writes the shared pgfplots styles; `build_latex.py` assembles
everything under `figures/tex/`. It requires the CSVs of all original experiment
scripts; the tables of the revision scripts are only built if their CSVs exist. A single
table can also be regenerated directly, e.g.

```
./venv/bin/python -c "import sys; sys.path.insert(0, 'scripts/paper'); \
import build_latex as b; b.table_failures()"
```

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
| `scope` | ~1.7 min | | | |

Scripts added during the first review round (measured on a 16-thread AMD Ryzen 7 PRO
8840HS laptop):

| script | time | | script | time |
|---|--:|---|---|--:|
| `dataset` | ~45 s | | `window_horizon` | ~6 min |
| `failures` | ~30 s | | `neighbour_info` | ~31 min |
| `ttm` | ~1 min | | | |

A full experiment rebuild takes **about 3 hours**, dominated by the dropout sweeps
(`robustness`, `train_dropout`, `neighbour_info`); data preparation (§3) adds a few
minutes (about 4 min on the machine above). Times scale with the horizons, dropout
rates, and seeds in each script's `CONFIG` block and with the available CPU cores.

## 5. Repository layout

```
src/                 core library
  data_loader.py       read raw highD tracks/meta
  labeling.py          per-track manoeuvre labels
  features.py          raw → labelled ego-feature table (stage 1)
  anticipation.py      horizon-band labels, transition-matrix estimation, onset of lateral motion
  preprocessing.py     neighbour-slot definitions, imputation helpers
  intention_filter.py  feature scopes, GBM/GMM emission, scaled-likelihood, Bayes filter
                       (per-frame and vectorised windowed version)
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
