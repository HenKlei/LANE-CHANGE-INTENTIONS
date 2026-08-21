"""Consistency check across the paper experiments.

All scripts share one harness (identical context load, calib/eval split at seed 7,
feature set, GBM params, filter window, dropout seeds). So any method that appears
in two experiments under the same conditions MUST produce the same number. This
reads the saved CSVs and asserts the shared anchor points match, catching any
accidental divergence before tables/figures are built.

Run the experiments first, then: ./venv/bin/python scripts/paper/check_consistency.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
TOL = 0.05  # percentage points

fails = []


def check(name, a, b):
    d = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    ok = d <= TOL
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max|Δ| = {d:.3f} pp")
    if not ok:
        fails.append(name)


print("consistency check (shared anchors across experiments)")

# (1) GMM-marg curve must be identical in paper_robustness and paper_train_dropout
rob = pd.read_csv(FIG / "paper_robustness_dropout.csv")
trn = pd.read_csv(FIG / "paper_train_dropout.csv")
m = rob[["type", "rho", "GMM-marg"]].merge(
    trn[["type", "rho", "GMM-marg"]], on=["type", "rho"], suffixes=("_rob", "_trn"))
check("GMM-marg: robustness vs train_dropout (iid+bursty, all rho)",
      m["GMM-marg_rob"], m["GMM-marg_trn"])

print("\nCONSISTENCY: " + ("ALL PASS" if not fails else f"FAILURES -> {fails}"))
sys.exit(1 if fails else 0)
