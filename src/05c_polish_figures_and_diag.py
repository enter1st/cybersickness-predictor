import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

seg = pd.read_parquet("local_data/processed/segments.parquet").sort_values(["name", "seg_idx"]).reset_index(drop=True)
oof = pd.read_parquet("results/oof_all.parquet")
met = pd.read_csv("results/metrics_all.csv")

# --- 0. Diagnostic: Why high cum_mm_rot_mean has negative SHAP ---
seg["cum_mm_rot_mean"] = seg.groupby("name", sort=False)["mm_rot_mean"].expanding().mean().reset_index(level=0, drop=True)
seg["cam_head_ratio"] = seg["cam_trans_mean"] / (seg["head_speed_mean"] + 0.05)
diag = seg.groupby("game").agg(
    actual_risk=("at_risk", "mean"),
    cum_mm_rot_mean=("cum_mm_rot_mean", "mean"),
    cam_head_ratio=("cam_head_ratio", "mean"),
    stick_active=("stick_active", "mean"),
    btn_rate=("btn_rate", "mean"),
).sort_values("actual_risk")
print("\n=== Per-Game Feature Diagnostic (Sorted by Actual Risk) ===")
print(diag.round(3).to_string())

# --- 1. Polish fig_game_comfort.png (drop 'game' label + add tier annotations) ---
g_stat = oof.groupby("game").agg(
    actual_risk=("at_risk", "mean"),
    mean_rating=("rating", "mean"),
    n=("rating", "size"),
).sort_values("actual_risk")

fig, ax = plt.subplots(figsize=(8.4, 4.5))
bar_colors = ["#2ca02c" if r < 0.30 else ("#f0ad4e" if r < 0.50 else "#d9534f") for r in g_stat["actual_risk"]]
g_stat["actual_risk"].plot(kind="barh", color=bar_colors, ax=ax)
for i, (r, m, n) in enumerate(zip(g_stat["actual_risk"], g_stat["mean_rating"], g_stat["n"])):
    ax.text(r + 0.01, i, f"{r*100:.1f}% (avg {m:.2f}, n={n})", va="center", fontsize=8.5)
ax.axvline(0.30, color="gray", linestyle=":", linewidth=1.1)
ax.axvline(0.50, color="gray", linestyle=":", linewidth=1.1)
ax.text(0.15, 9.65, "Comfortable (<30%)", ha="center", fontsize=8, color="#2ca02c", fontweight="bold")
ax.text(0.40, 9.65, "Moderate (30–50%)", ha="center", fontsize=8, color="#b87700", fontweight="bold")
ax.text(0.68, 9.65, "Intense (>50%)", ha="center", fontsize=8, color="#c9302c", fontweight="bold")
ax.set_ylabel("")
ax.set_xlabel("Share of At-Risk Segments (MS_rating >= 2)")
ax.set_title("VR.net 10-Game Subset: Cybersickness Risk & Comfort Tiers", pad=12)
ax.set_xlim(0, 0.90)
ax.set_ylim(-0.6, 10.2)
plt.tight_layout()
plt.savefig("figures/fig_game_comfort.png", dpi=220, bbox_inches="tight")
plt.close()

# --- 2. Polish fig_ablation.png (color > baseline cleanly) ---
full_pr = met[(met["experiment"] == "Exp1_Main") & (met["model"] == "XGBoost")]["pr_auc"].mean()
ab = met[met["experiment"] == "Exp3_GroupAblation"].groupby("model")["pr_auc"].mean()
ab = pd.concat([ab, pd.Series({"XGBoost (Full 39)": full_pr})]).sort_values()

fig, ax = plt.subplots(figsize=(8.0, 4.5))
colors = []
for k, v in ab.items():
    if "+Screen" in k:
        colors.append("#1f7a1f")
    elif "(-Head)" in k:
        colors.append("#4caf50")
    elif "Full" in k:
        colors.append("#2b6cb0")
    elif v > full_pr:
        colors.append("#7f8c8d")   # neutral gray for tiny +0.003 noise gain
    else:
        colors.append("#d9534f")
ab.plot(kind="barh", color=colors, ax=ax)
ax.axvline(full_pr, color="#2b6cb0", linestyle="--", linewidth=1)
for i, v in enumerate(ab.values):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlabel("5-Fold Participant-Grouped PR-AUC")
ax.set_title("Exp 2 & 3: Feature Group & Multimodal Ablation (XGBoost)")
ax.set_xlim(ab.min() - 0.025, ab.max() + 0.03)
plt.tight_layout()
plt.savefig("figures/fig_ablation.png", dpi=220, bbox_inches="tight")
plt.close()

# --- 3. Fix clipping on fig_rq3_game_holdout.png ---
rq3 = met[met["experiment"] == "Exp5_RQ3_Holdout"]
game_order = oof.groupby("game")["at_risk"].mean().sort_values().index.tolist()
models_show = ["Elapsed-time rule", "XGBoost (-Head)", "Small Screen CNN", "Sensor+Screen Fusion", "Causal Session GRU"]
avail = [m for m in models_show if m in rq3["model"].unique()]
piv = rq3.pivot(index="split", columns="model", values="pr_auc").loc[game_order, avail]

fig, ax = plt.subplots(figsize=(10.8, 4.8))
piv.plot(kind="bar", ax=ax, width=0.82)
ax.set_ylabel("Unseen-Game PR-AUC")
ax.set_xlabel("")
ax.set_title("Exp 5 (RQ3): Pool-Safe Leave-One-Game-Out PR-AUC Across 10 Unseen Games")
ax.legend(loc="upper left", ncol=3, fontsize=8.5)
plt.xticks(rotation=30, ha="right")
ax.set_ylim(0, 1.02)
plt.subplots_adjust(bottom=0.22)
plt.savefig("figures/fig_rq3_game_holdout.png", dpi=220, bbox_inches="tight", pad_inches=0.15)
plt.close()

print("\nPolished fig_game_comfort.png, fig_ablation.png, and fig_rq3_game_holdout.png")
