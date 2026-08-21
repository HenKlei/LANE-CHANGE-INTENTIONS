"""Build the consolidated anticipation modeling table:
   ego kinematics + driver-relative anticipation labels + 8-neighbour surround
   features, joined on (recordingId, trackId, frame).

Also estimates the transition matrix from the data and compares it to a
hand-set reference matrix.

Inputs  (data/processed_data/):
    final_features.csv      ego kinematics + laneId (the labelled tracks)
    neighbor_features.csv   8-neighbour gap features (driver-relative)
Output:
    data/processed_data/model_table.csv

Memory-safe: the labelled frame is held in memory (few columns); the large
neighbour file is streamed in chunks and inner-joined chunk by chunk.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.anticipation import add_anticipation_labels, estimate_transition_matrix, STATE_NAMES

PROC = ROOT / "data" / "processed_data"
OUT = PROC / "model_table.csv"
HORIZON_S, FPS = 3.0, 25

EGO_COLS = ["recordingId", "trackId", "frame", "laneId", "vx", "vy", "ax", "ay"]
NBR_COLS = [f"{s}_{q}" for s in
            ["ego_pre", "ego_fol", "left_pre", "left_along", "left_fol",
             "right_pre", "right_along", "right_fol"] for q in ("dx", "dv", "present")]

# 1) labels ---------------------------------------------------------------
print("loading ego/kinematic frame + labelling ...")
ego = pd.read_csv(PROC / "final_features.csv", usecols=EGO_COLS)
ego = add_anticipation_labels(ego, horizon_s=HORIZON_S, fps=FPS)
print("  side dist (tracks):",
      ego.drop_duplicates(["recordingId", "trackId"])["side"].value_counts().to_dict())
print("  y_intent frame dist:", ego["y_intent"].value_counts().to_dict(),
      f"  positives={ (ego.y_intent!=0).mean():.2%}")

# 2) transition matrix: data vs hand-set ----------------------------------
A_mle, counts = estimate_transition_matrix(ego, "y_intent", alpha=0.0)
A_lap, _ = estimate_transition_matrix(ego, "y_intent", alpha=1.0)
A_hand = np.array([[0.99, 0.005, 0.005], [0.05, 0.95, 0.0], [0.05, 0.0, 0.95]])

def show_mat(A, name):
    print(f"\n{name}")
    print("            ->LK      ->LEFT    ->RIGHT")
    for i, s in STATE_NAMES.items():
        print(f"   {s:>5} " + "  ".join(f"{A[i, j]:8.5f}" for j in range(3)))

print("\n=== TRANSITION MATRIX: data-estimated vs hand-set ===")
print("\nraw transition counts (within-track):")
for i, s in STATE_NAMES.items():
    print(f"   {s:>5} " + "  ".join(f"{counts[i, j]:>9d}" for j in range(3)))
show_mat(A_mle, "data MLE (alpha=0):")
show_mat(A_lap, "data MLE (Laplace alpha=1):")
show_mat(A_hand, "hand-set (reference):")

H = int(HORIZON_S * FPS)
def p_change_within_H(A):
    a, c = A[0, 1], A[0, 2]
    return 1 - (1 - a - c) ** H
print(f"\nimplied P(a change starts within {HORIZON_S}s | currently LK):")
print(f"   data MLE   : K->LEFT={A_mle[0,1]:.6f}/frame  K->RIGHT={A_mle[0,2]:.6f}/frame"
      f"   => P(change in {HORIZON_S}s)={p_change_within_H(A_mle):.3f}")
print(f"   hand-set   : K->LEFT={A_hand[0,1]:.6f}/frame  K->RIGHT={A_hand[0,2]:.6f}/frame"
      f"   => P(change in {HORIZON_S}s)={p_change_within_H(A_hand):.3f}")

# 3) join surround features in chunks -------------------------------------
print("\nstreaming neighbour features and joining ...")
keep_ego = EGO_COLS + ["side", "ttlc_s", "y_intent"]
ego_idx = ego[keep_ego].set_index(["recordingId", "trackId", "frame"])
if OUT.exists():
    OUT.unlink()
written = 0
header = True
for chunk in pd.read_csv(PROC / "neighbor_features.csv", chunksize=1_000_000):
    chunk = chunk.set_index(["recordingId", "trackId", "frame"])
    j = ego_idx.join(chunk[NBR_COLS], how="inner")
    j.reset_index().to_csv(OUT, mode="a", header=header, index=False)
    written += len(j)
    header = False
    print(f"  wrote {written:,} rows")

print(f"\nsaved {OUT}  ({written:,} rows)")
