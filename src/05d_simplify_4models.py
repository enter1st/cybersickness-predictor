import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, recall_score

met = pd.read_csv("results/metrics_all.csv")
oof = pd.read_parquet("results/oof_all.parquet")

# Optional 1D-CNN OOF column if saved
cnn_col = next((c for c in oof.columns if "cnn" in c.lower()), None)
time_col = next((c for c in oof.columns if "time" in c.lower() and "prob" in c.lower()), None)
print("OOF columns detected:", list(oof.columns))

# --- 1. Update fig_rq3_game_holdout.png (Elapsed-time, XGBoost -Head, 1D-CNN) ---
rq3 = met[met["experiment"] == "Exp5_RQ3_Holdout"]
game_order = oof.groupby("game")["at_risk"].mean().sort_values().index.tolist()
models_show = ["Elapsed-time rule", "XGBoost (-Head)", "1D-CNN"]
avail = [m for m in models_show if m in rq3["model"].unique()]
piv = rq3.pivot(index="split", columns="model", values="pr_auc").loc[game_order, avail]

fig, ax = plt.subplots(figsize=(10.5, 4.6))
piv.plot(kind="bar", ax=ax, width=0.78, color=["#2b6cb0", "#2ca02c", "#e67e22"][:len(avail)])
ax.set_ylabel("Unseen-Game PR-AUC")
ax.set_xlabel("")
ax.set_title("Exp 5 (RQ3): Pool-Safe Leave-One-Game-Out PR-AUC Across 10 Unseen Games")
ax.legend(loc="upper left", ncol=3, fontsize=9)
plt.xticks(rotation=30, ha="right")
ax.set_ylim(0, 1.02)
plt.subplots_adjust(bottom=0.22)
plt.savefig("figures/fig_rq3_game_holdout.png", dpi=220, bbox_inches="tight", pad_inches=0.15)
plt.close()

# --- 2. Update fig_case_study_timeline.png (XGBoost -Head [+ 1D-CNN if in OOF]) ---
sub = oof[oof["name"] == "126_2_Kawaii_Daycare"].sort_values("elapsed_min").reset_index(drop=True)
fig, ax1 = plt.subplots(figsize=(8.6, 4.2))
ax1.plot(sub["elapsed_min"], sub["prob_xgb_nohead"], "o-", color="#2b6cb0", linewidth=2.2, label="XGBoost (-Head) Risk Prob")
if cnn_col:
    ax1.plot(sub["elapsed_min"], sub[cnn_col], "s--", color="#e67e22", linewidth=1.8, label="1D-CNN Risk Prob")
elif time_col:
    ax1.plot(sub["elapsed_min"], sub[time_col], "--", color="#7f8c8d", linewidth=1.6, label="Elapsed-Time Baseline")
ax1.axhline(0.50, color="gray", linestyle=":", linewidth=1.1, label="Default Threshold (0.50)")
ax1.set_xlabel("Elapsed Play Time (minutes)")
ax1.set_ylabel("Predicted Risk Probability")
ax1.set_ylim(0, 1.05)

ax2 = ax1.twinx()
ax2.step(sub["elapsed_min"], sub["rating"], where="mid", color="#d9534f", linewidth=2.1, alpha=0.85, label="Actual MS_rating (1-5)")
ax2.set_ylabel("Player Self-Reported MS_rating", color="#d9534f")
ax2.set_ylim(0.5, 5.5)
ax2.set_yticks([1, 2, 3, 4, 5])

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)
plt.title("Exp 6: Session Risk Timeline Case Study (126_2_Kawaii_Daycare)")
plt.tight_layout()
plt.savefig("figures/fig_case_study_timeline.png", dpi=220, bbox_inches="tight")
plt.close()

# --- 3. Update fig_threshold_tradeoff.png (XGBoost -Head, 5-Fold OOF) ---
y_true = oof["at_risk"].values.astype(int)
y_prob = oof["prob_xgb_nohead"].values
ths = np.linspace(0.15, 0.85, 71)
missed, fpr_list, f1s = [], [], []
neg_total = (y_true == 0).sum()
for t in ths:
    pred = (y_prob >= t).astype(int)
    missed.append(1.0 - recall_score(y_true, pred, zero_division=0))
    fpr_list.append(((pred == 1) & (y_true == 0)).sum() / neg_total)
    f1s.append(f1_score(y_true, pred, zero_division=0))
best_idx = int(np.argmax(f1s))
best_t, best_f1 = ths[best_idx], f1s[best_idx]

fig, ax = plt.subplots(figsize=(8.0, 4.3))
ax.plot(ths, missed, color="#d9534f", linewidth=2.1, label="Missed Risky Segments (1 - Recall)")
ax.plot(ths, fpr_list, color="#f0ad4e", linewidth=2.1, label="False Alarm Rate (FPR)")
ax.plot(ths, f1s, color="#2b6cb0", linestyle="--", linewidth=2.1, label="F1 Score")
ax.axvline(best_t, color="gray", linestyle=":", linewidth=1.3, label=f"Max F1 threshold ({best_t:.2f}, F1={best_f1:.2f})")
ax.set_xlabel("Risk Probability Threshold")
ax.set_ylabel("Rate / Score")
ax.set_title("Exp 7: Operating-Point Trade-Off (XGBoost -Head, 5-Fold OOF)")
ax.grid(alpha=0.25)
ax.legend(loc="upper right", fontsize=8.5)
plt.tight_layout()
plt.savefig("figures/fig_threshold_tradeoff.png", dpi=220, bbox_inches="tight")
plt.close()

# --- 4. Rewrite notebooks/05_inspector_demo.ipynb for XGBoost (-Head) + TreeSHAP ---
nb_path = Path("notebooks/05_inspector_demo.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))

for cell in nb["cells"]:
    src = "".join(cell["source"])
    if cell["cell_type"] == "markdown":
        src = src.replace(
            "out-of-fold predictions from our Causal Session GRU (segment risk score) and XGBoost (-Head) SHAP (per-minute root cause and developer fix recommendation).",
            "out-of-fold predictions from our regularized XGBoost (-Head) model (segment risk score) paired with TreeSHAP (per-minute root cause and developer fix recommendation)."
        )
        src = src.replace(
            "out-of-fold predictions from our **Causal Session GRU** (segment risk score) and **XGBoost (-Head) SHAP** (per-minute root cause and developer fix recommendation).",
            "out-of-fold predictions from our regularized **XGBoost (-Head)** model (segment risk score) paired with **TreeSHAP** (per-minute root cause and developer fix recommendation)."
        )
    elif cell["cell_type"] == "code":
        if "def inspect_session" in src:
            src = """def inspect_session(session_name, threshold=0.50):
    sub = oof[oof['name'] == session_name].sort_values('elapsed_min').reset_index(drop=True)
    sh = shap_df[shap_df['name'] == session_name].sort_values('seg_idx').reset_index(drop=True)
    assert len(sub) > 0, f'Session not found: {session_name}'

    # Use XGBoost (-Head) out-of-fold risk probabilities paired with TreeSHAP attribution
    risk = sub['prob_xgb_nohead']
    tier_pred = comfort_tier(risk.mean())
    tier_true = comfort_tier(sub['at_risk'].mean())

    print('=' * 78)
    print(f'SESSION REPORT: {session_name} ({sub["game"].iloc[0]})')
    print(f'Predicted Comfort Tier: {tier_pred} (mean risk = {risk.mean():.2f}) | Actual: {tier_true} (mean MS_rating = {sub["rating"].mean():.2f})')
    print('=' * 78)

    flagged = []
    for i, row in sub.iterrows():
        if risk.iloc[i] >= threshold:
            sv = sh.loc[i, feat_cols]
            top_f = sv.idxmax()
            cause, fix = explain_feature(top_f)
            flagged.append({
                'Minute': int(row['elapsed_min']),
                'Risk_Score': round(float(risk.iloc[i]), 2),
                'Actual_MS': int(row['rating']),
                'Top_Feature': top_f,
                'Likely_Cause': cause,
                'Suggested_Fix': fix,
            })

    fig, ax1 = plt.subplots(figsize=(9, 4.2))
    ax1.plot(sub['elapsed_min'], risk, 'o-', color='#2b6cb0', linewidth=2.3, label='XGBoost (-Head) Risk Score')
    ax1.axhspan(threshold, 1.05, color='#d9534f', alpha=0.08, label=f'Risk Threshold ({threshold:.2f})')
    ax1.axhline(threshold, color='#d9534f', linestyle=':', linewidth=1.2)
    ax1.set_xlabel('Elapsed Play Time (minutes)')
    ax1.set_ylabel('Predicted Cybersickness Risk')
    ax1.set_ylim(0, 1.05)

    ax2 = ax1.twinx()
    ax2.step(sub['elapsed_min'], sub['rating'], where='mid', color='#d9534f', linewidth=2, alpha=0.75, label='Actual MS_rating (1-5)')
    ax2.set_ylabel('Actual MS_rating', color='#d9534f')
    ax2.set_ylim(0.5, 5.5); ax2.set_yticks([1, 2, 3, 4, 5])

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8.5)
    plt.title(f'VR Sickness Inspector Timeline: {session_name} | Predicted: {tier_pred}')
    plt.tight_layout()
    plt.show()

    if flagged:
        display(pd.DataFrame(flagged))
    else:
        print('No segments exceeded the risk threshold.')
"""
        elif "# Demo 2:" in src:
            src = """# Demo 2: Representative Intense locomotion session vs. Comfortable boxing session
oof_tmp = oof.assign(risk=oof['prob_xgb_nohead'])

cp_agg = oof_tmp[oof_tmp['game'] == 'City_Parkour'].groupby('name').agg(
    n=('rating', 'size'), rating=('rating', 'mean'), risk=('risk', 'mean')
)
cp_long = cp_agg[(cp_agg['n'] >= 8) & (cp_agg['rating'] >= 2.0)]
high_sess = (cp_long if len(cp_long) else cp_agg).sort_values('risk', ascending=False).index[0]

hb_agg = oof_tmp[oof_tmp['game'] == 'Horizon_Boxing'].groupby('name').agg(
    rating=('rating', 'mean'), risk=('risk', 'mean')
)
hb_low = hb_agg[hb_agg['rating'] <= 1.2]
low_sess = (hb_low if len(hb_low) else hb_agg).sort_values('risk', ascending=True).index[0]

inspect_session(high_sess, threshold=0.50)
inspect_session(low_sess, threshold=0.50)

# Demo 3: Honest Failure Mode (False positive on a high-tolerance player in Horizon_Boxing)
fp_sess = (hb_low if len(hb_low) else hb_agg).sort_values('risk', ascending=False).index[0]
inspect_session(fp_sess, threshold=0.50)
"""
    cell["source"] = src.splitlines(keepends=True)

nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Updated 3 figures + 05_inspector_demo.ipynb cleanly (XGBoost -Head Max F1 threshold = {best_t:.2f}, F1 = {best_f1:.2f}).")
