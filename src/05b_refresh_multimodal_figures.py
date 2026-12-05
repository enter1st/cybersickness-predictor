import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

met = pd.read_csv("results/metrics_all.csv")
oof = pd.read_parquet("results/oof_all.parquet")

# --- 1. Updated Exp 2 & 3 Ablation Plot (includes XGBoost -Head +Screen) ---
full_pr = met[(met["experiment"] == "Exp1_Main") & (met["model"] == "XGBoost")]["pr_auc"].mean()
ab = met[met["experiment"] == "Exp3_GroupAblation"].groupby("model")["pr_auc"].mean()
ab = pd.concat([ab, pd.Series({"XGBoost (Full 39)": full_pr})]).sort_values()

plt.figure(figsize=(8.0, 4.5))
colors = []
for k in ab.index:
    if "+Screen" in k:
        colors.append("#1f7a1f")
    elif "(-Head)" in k:
        colors.append("#4caf50")
    elif "Full" in k:
        colors.append("#2b6cb0")
    else:
        colors.append("#d9534f")

ax = ab.plot(kind="barh", color=colors)
plt.axvline(full_pr, color="#2b6cb0", linestyle="--", linewidth=1)
for i, v in enumerate(ab.values):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
plt.xlabel("5-Fold Participant-Grouped PR-AUC")
plt.title("Exp 2 & 3: Feature Group & Multimodal Ablation (XGBoost)")
plt.xlim(ab.min() - 0.025, ab.max() + 0.03)
plt.tight_layout()
plt.savefig("figures/fig_ablation.png", dpi=200, bbox_inches="tight")
plt.close()

# --- 2. Updated Exp 5 (RQ3) Unseen-Game Hold-Out Plot (Sensor vs. Screen vs. Fusion) ---
rq3 = met[met["experiment"] == "Exp5_RQ3_Holdout"]
game_order = oof.groupby("game")["at_risk"].mean().sort_values().index.tolist()
models_show = [
    "Elapsed-time rule",
    "XGBoost (-Head)",
    "Small Screen CNN",
    "Sensor+Screen Fusion",
    "Causal Session GRU",
]
avail = [m for m in models_show if m in rq3["model"].unique()]
piv = rq3.pivot(index="split", columns="model", values="pr_auc").loc[game_order, avail]

ax = piv.plot(kind="bar", figsize=(10.5, 4.4), width=0.82)
ax.set_ylabel("Unseen-Game PR-AUC")
ax.set_xlabel("")
ax.set_title("Exp 5 (RQ3): Pool-Safe Leave-One-Game-Out PR-AUC Across 10 Unseen Games")
ax.legend(loc="upper left", ncol=3, fontsize=8.5)
plt.xticks(rotation=30, ha="right")
plt.ylim(0, 1.02)
plt.tight_layout()
plt.savefig("figures/fig_rq3_game_holdout.png", dpi=200, bbox_inches="tight")
plt.close()

print("Updated figures/fig_ablation.png and figures/fig_rq3_game_holdout.png")
