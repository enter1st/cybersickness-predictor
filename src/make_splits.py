import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROC = "local_data/processed"
seg = pd.read_parquet(f"{PROC}/segments.parquet")

bad = 0
for name, grp in seg.groupby("name", sort=False):
    npy_path = f"{PROC}/sessions/{name}.npy"
    if not os.path.exists(npy_path):
        print("MISSING NPY:", name)
        bad += 1
        continue
    X = np.load(npy_path)
    if X.shape[0] != len(grp):
        print(f"ROW MISMATCH {name}: parquet={len(grp)} vs npy={X.shape[0]}")
        bad += 1
assert bad == 0, f"Found {bad} alignment issues!"

print(
    f"Alignment OK: {len(seg)} segments | {seg['name'].nunique()} sessions | "
    f"{seg['participant'].nunique()} participants | {seg['game'].nunique()} games"
)
print(f"Class balance (at_risk=1): {seg['at_risk'].mean():.3f} ({seg['at_risk'].sum()}/{len(seg)})")

na_rates = seg.isna().mean().sort_values(ascending=False)
print("\nTop NaN rates:")
print(na_rates[na_rates > 0].head(10) if (na_rates > 0).any() else "  None (0% NaN)")

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
seg["fold"] = -1
for fold, (_, val_idx) in enumerate(sgkf.split(seg, seg["at_risk"], groups=seg["participant"])):
    seg.loc[val_idx, "fold"] = fold

assert seg.groupby("participant")["fold"].nunique().max() == 1, "Participant leakage detected!"
print("\nFold summary:")
print(
    seg.groupby("fold").agg(
        n=("at_risk", "size"),
        pos_rate=("at_risk", "mean"),
        participants=("participant", "nunique"),
    )
)

game_pids = seg.groupby("game")["participant"].apply(set).to_dict()
print("\nShared-participant pools (for RQ3 game hold-out):")
for g, pids in sorted(game_pids.items()):
    overlaps = sorted(g2 for g2, p2 in game_pids.items() if g2 != g and (pids & p2))
    print(f"  {g:20s}: {len(pids):2d} players | overlaps with: {overlaps if overlaps else 'none'}")

fold_cols = ["name", "game", "participant", "session", "seg_idx", "rating", "at_risk", "fold"]
seg[fold_cols].to_csv(f"{PROC}/folds.csv", index=False)
print(f"\nSaved locked splits to {PROC}/folds.csv")
