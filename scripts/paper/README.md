# Paper result scripts

Each `paper_*.py` script regenerates one part of the paper's results, reading
`data/processed_data/model_table.csv` and writing a CSV (+ a quick-look PNG) into
`figures/`. `build_latex.py` then turns those CSVs into `figures/tex/{tables,fig,dat}`.

For **setup, data preparation, the full run order, and the script → figure/table
map**, see the top-level [`README.md`](../../README.md). This file documents only the
shared experimental protocol that the scripts hold fixed for comparability.

All scripts share the harness in `src/experiment.py` (context load, calib/eval split,
model training, occlusion, stacking) and operate on the **compact 16-feature**
observation (4 ego kinematics + 6 neighbour slots × {Δx, Δv}). Each has a `CONFIG`
block at the top for horizons, dropout rates, seeds, etc.

## Conventions (kept identical across scripts for comparability)

- **Eval set**: `calib_eval_split(ctx, seed=7)` splits the held-out test tracks 50/50;
  every script evaluates on the same **eval half** (`paper_calibration` additionally
  uses the calibration half to fit the calibrators). Instant seeds `400+sd` are shared.
- **Training regime**: the generative **GMM is always clean-trained** (marginalisation
  handles missingness at inference — occlusion-agnostic). The **discriminative GBMs use
  their best training by default**: `sentinel`/`mean` are **mixture-dropout-augmented**
  (`train_gbm(augment=True, ...)`, rates ~U[0,0.8]); `LOCF` is clean (no per-instant
  augmentation analog). `paper_train_dropout.py` is the experiment that *justifies* this
  — it shows clean-trained naive imputation collapses under occlusion while augmentation
  restores it, and the GMM needs neither.
- **Calibration** (`paper_calibration.py`) compares the raw belief against **isotonic,
  beta, and Venn-ABERS**, all extended to three classes through the *same* one-vs-rest +
  normalise wrapper (`src/calibration.py`), so only the binary map differs.
- **`check_consistency.py`** reads the CSVs and asserts shared anchor points match across
  scripts (run it after regenerating results, before `build_latex.py`).
