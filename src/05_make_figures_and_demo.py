import json
import os
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
os.makedirs("notebooks", exist_ok=True)

# --- 1. Refresh v2 SHAP Summary Plot (XGBoost -Head, 32 features) ---
seg = pd.read_parquet("local_data/processed/segments.parquet")
folds = pd.read_csv("local_data/processed/folds.csv")
df = seg.merge(folds[["name", "seg_idx", "fold"]], on=["name", "seg_idx"], how="inner")
df = df.sort_values(["name", "seg_idx"]).reset_index(drop=True)

df["vection_trans"] = df["cam_trans_mean"] - df["head_speed_mean"]
df["vection_rot"] = df["cam_rot_mean"] - df["head_ang_mean"]
df["cam_head_ratio"] = df["cam_trans_mean"] / (df["head_speed_mean"] + 0.05)
g = df.groupby("name", sort=False)
for col, out_col in [
    ("cam_trans_mean", "cum_cam_trans_mean"), ("cam_rot_mean", "cum_cam_rot_mean"),
    ("mm_trans_mean", "cum_mm_trans_mean"),   ("mm_rot_mean", "cum_mm_rot_mean"),
    ("vection_trans", "cum_vection_trans"),   ("stick_active", "cum_stick_active"),
]:
    df[out_col] = g[col].expanding().mean().reset_index(level=0, drop=True)
for col, out_col in [
    ("stick_active", "cum_stick_dose"), ("mm_trans_mean", "cum_mm_trans_dose"),
    ("mm_rot_mean", "cum_mm_rot_dose"), ("cam_rot_mean", "cum_cam_rot_dose"),
]:
    df[out_col] = g[col].transform(lambda s: s.fillna(0.0).cumsum())

shap_df = pd.read_parquet("results/oof_shap_nohead.parquet")
feat_cols = [c for c in shap_df.columns if c not in ("name", "seg_idx")]
X_disp = df[feat_cols].fillna(df[feat_cols].median())

plt.figure(figsize=(8.0, 5.4))
shap.summary_plot(shap_df[feat_cols].values, X_disp, max_display=12, show=False)
plt.title("Exp 4: XGBoost (-Head) Out-of-Fold SHAP Importance (Top 12)")
plt.tight_layout()
plt.savefig("figures/fig_shap_summary.png", dpi=200, bbox_inches="tight")
plt.close()

# --- 2. Refresh v2 Feature Group Ablation Plot ---
met = pd.read_csv("results/metrics_all.csv")
full_pr = met[(met["experiment"] == "Exp1_Main") & (met["model"] == "XGBoost")]["pr_auc"].mean()
ab = met[met["experiment"] == "Exp3_GroupAblation"].groupby("model")["pr_auc"].mean()
ab = pd.concat([ab, pd.Series({"XGBoost (Full 39)": full_pr})]).sort_values()

plt.figure(figsize=(7.6, 4.2))
colors = [
    "#2ca02c" if "(-Head)" in k else ("#2b6cb0" if "Full" in k else "#d9534f")
    for k in ab.index
]
ax = ab.plot(kind="barh", color=colors)
plt.axvline(full_pr, color="#2b6cb0", linestyle="--", linewidth=1)
for i, v in enumerate(ab.values):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
plt.xlabel("5-Fold Participant-Grouped PR-AUC")
plt.title("Exp 2 & 3: Feature Group Ablation (XGBoost)")
plt.xlim(ab.min() - 0.03, ab.max() + 0.035)
plt.tight_layout()
plt.savefig("figures/fig_ablation.png", dpi=200, bbox_inches="tight")
plt.close()

# --- 3. Dataset Risk Distribution by Game (for Section II) ---
oof = pd.read_parquet("results/oof_all.parquet")
g_stat = oof.groupby("game").agg(
    actual_risk=("at_risk", "mean"),
    mean_rating=("rating", "mean"),
    n=("rating", "size"),
).sort_values("actual_risk")

plt.figure(figsize=(8.2, 4.4))
bar_colors = [
    "#2ca02c" if r < 0.30 else ("#f0ad4e" if r < 0.50 else "#d9534f")
    for r in g_stat["actual_risk"]
]
ax = g_stat["actual_risk"].plot(kind="barh", color=bar_colors)
for i, (r, m, n) in enumerate(zip(g_stat["actual_risk"], g_stat["mean_rating"], g_stat["n"])):
    ax.text(r + 0.01, i, f"{r*100:.1f}% (avg {m:.2f}, n={n})", va="center", fontsize=8.5)
plt.axvline(0.30, color="gray", linestyle=":", linewidth=1)
plt.axvline(0.50, color="gray", linestyle=":", linewidth=1)
plt.xlabel("Share of At-Risk Segments (MS_rating >= 2)")
plt.title("VR.net 10-Game Subset: Cybersickness Risk & Comfort Tiers")
plt.xlim(0, 0.88)
plt.tight_layout()
plt.savefig("figures/fig_game_comfort.png", dpi=200, bbox_inches="tight")
plt.close()

# --- 4. Generate notebooks/05_inspector_demo.ipynb ---
def md_cell(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}

def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}

nb = {
    "cells": [
        md_cell([
            "# VR Sickness Inspector — Interactive Demo\n",
            "**ITE 351 AI & Applications · Group 10 · Hanyang University**\n\n",
            "Inspects any VR.net gameplay session using out-of-fold predictions from our **Causal Session GRU** (segment risk score) and **XGBoost (-Head) SHAP** (per-minute root cause and developer fix recommendation)."
        ]),
        code_cell([
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n\n",
            "oof = pd.read_parquet('../results/oof_all.parquet')\n",
            "shap_df = pd.read_parquet('../results/oof_shap_nohead.parquet')\n",
            "feat_cols = [c for c in shap_df.columns if c not in ('name', 'seg_idx')]\n\n",
            "CAUSE_MAP = {\n",
            "    'mm_rot':   ('Rotational visual-vestibular mismatch', 'Enable snap turning (30-45 deg) or cap angular camera speed.'),\n",
            "    'mm_trans': ('Translational visual-vestibular mismatch', 'Add dynamic FOV tunneling vignette during artificial movement.'),\n",
            "    'vection':  ('Strong optic flow without head motion', 'Reduce acceleration ramps and add a static cockpit/horizon reference.'),\n",
            "    'cam_head': ('High virtual-to-real motion ratio', 'Switch continuous sliding to teleportation or blink locomotion.'),\n",
            "    'cam_rot':  ('Fast virtual camera rotation', 'Avoid forced camera turns; lock horizon roll/pitch.'),\n",
            "    'cam_trans':('High virtual camera speed', 'Lower max locomotion speed or smooth sudden speed spikes.'),\n",
            "    'stick':    ('Sustained thumbstick locomotion', 'Offer teleport mode and comfort vignette tied to thumbstick magnitude.'),\n",
            "    'btn':      ('High button/action intensity', 'Pace rapid action bursts with brief stationary recovery beats.'),\n",
            "    'elapsed':  ('Cumulative exposure duration', 'Insert natural rest checkpoints every 5-8 minutes.'),\n",
            "}\n\n",
            "def explain_feature(fname):\n",
            "    for key, val in CAUSE_MAP.items():\n",
            "        if key in fname:\n",
            "            return val\n",
            "    return ('General motion load', 'Review camera smoothing and locomotion comfort options.')\n\n",
            "def comfort_tier(avg_risk):\n",
            "    if avg_risk < 0.35: return 'Comfortable'\n",
            "    if avg_risk < 0.55: return 'Moderate'\n",
            "    return 'Intense'\n\n",
            "print(f'Loaded {len(oof)} segments across {oof[\"name\"].nunique()} sessions and {oof[\"game\"].nunique()} games.')\n"
        ]),
        code_cell([
            "def inspect_session(session_name, threshold=0.50):\n",
            "    sub = oof[oof['name'] == session_name].sort_values('elapsed_min').reset_index(drop=True)\n",
            "    sh = shap_df[shap_df['name'] == session_name].sort_values('seg_idx').reset_index(drop=True)\n",
            "    assert len(sub) > 0, f'Session not found: {session_name}'\n\n",
            "    # Combine GRU risk (best PR-AUC) with XGBoost (-Head) SHAP attribution\n",
            "    risk = 0.5 * sub['prob_gru'] + 0.5 * sub['prob_xgb_nohead']\n",
            "    tier_pred = comfort_tier(risk.mean())\n",
            "    tier_true = comfort_tier(sub['at_risk'].mean())\n\n",
            "    print('=' * 78)\n",
            "    print(f'SESSION REPORT: {session_name} ({sub[\"game\"].iloc[0]})')\n",
            "    print(f'Predicted Comfort Tier: {tier_pred} (mean risk = {risk.mean():.2f}) | Actual: {tier_true} (mean MS_rating = {sub[\"rating\"].mean():.2f})')\n",
            "    print('=' * 78)\n\n",
            "    flagged = []\n",
            "    for i, row in sub.iterrows():\n",
            "        if risk.iloc[i] >= threshold:\n",
            "            sv = sh.loc[i, feat_cols]\n",
            "            top_f = sv.idxmax()\n",
            "            cause, fix = explain_feature(top_f)\n",
            "            flagged.append({\n",
            "                'Minute': int(row['elapsed_min']),\n",
            "                'Risk_Score': round(float(risk.iloc[i]), 2),\n",
            "                'Actual_MS': int(row['rating']),\n",
            "                'Top_Feature': top_f,\n",
            "                'Likely_Cause': cause,\n",
            "                'Suggested_Fix': fix,\n",
            "            })\n\n",
            "    fig, ax1 = plt.subplots(figsize=(9, 4.2))\n",
            "    ax1.plot(sub['elapsed_min'], sub['prob_gru'], 's--', color='#2ca02c', alpha=0.8, label='Causal Session GRU')\n",
            "    ax1.plot(sub['elapsed_min'], sub['prob_xgb_nohead'], 'o--', color='#2b6cb0', alpha=0.8, label='XGBoost (-Head)')\n",
            "    ax1.plot(sub['elapsed_min'], risk, '-', color='#111111', linewidth=2.3, label='Inspector Risk Score')\n",
            "    ax1.axhspan(threshold, 1.05, color='#d9534f', alpha=0.08, label=f'Risk Threshold ({threshold:.2f})')\n",
            "    ax1.axhline(threshold, color='#d9534f', linestyle=':', linewidth=1.2)\n",
            "    ax1.set_xlabel('Elapsed Play Time (minutes)')\n",
            "    ax1.set_ylabel('Predicted Cybersickness Risk')\n",
            "    ax1.set_ylim(0, 1.05)\n\n",
            "    ax2 = ax1.twinx()\n",
            "    ax2.step(sub['elapsed_min'], sub['rating'], where='mid', color='#d9534f', linewidth=2, alpha=0.7, label='Actual MS_rating (1-4)')\n",
            "    ax2.set_ylabel('Actual MS_rating', color='#d9534f')\n",
            "    ax2.set_ylim(0.5, 4.5); ax2.set_yticks([1, 2, 3, 4])\n\n",
            "    h1, l1 = ax1.get_legend_handles_labels()\n",
            "    h2, l2 = ax2.get_legend_handles_labels()\n",
            "    ax1.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8.5)\n",
            "    plt.title(f'VR Sickness Inspector Timeline: {session_name} | Predicted: {tier_pred}')\n",
            "    plt.tight_layout()\n",
            "    plt.show()\n\n",
            "    if flagged:\n",
            "        display(pd.DataFrame(flagged))\n",
            "    else:\n",
            "        print('No segments exceeded the risk threshold.')\n"
        ]),
        code_cell([
            "# Demo 1: Escalating session (Case Study)\n",
            "inspect_session('126_2_Kawaii_Daycare', threshold=0.50)\n"
        ]),
        code_cell([
            "# Demo 2: High-intensity locomotion game vs. low-risk boxing game\n",
            "high_sess = oof[oof['game'] == 'City_Parkour'].groupby('name')['rating'].mean().idxmax()\n",
            "low_sess  = oof[oof['game'] == 'Horizon_Boxing'].groupby('name')['rating'].mean().idxmin()\n",
            "inspect_session(high_sess, threshold=0.50)\n",
            "inspect_session(low_sess, threshold=0.50)\n"
        ]),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python (vr-sickness)", "language": "python", "name": "vr-sickness"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("notebooks/05_inspector_demo.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Refreshed figures/fig_shap_summary.png, figures/fig_ablation.png, figures/fig_game_comfort.png")
print("Generated notebooks/05_inspector_demo.ipynb")
