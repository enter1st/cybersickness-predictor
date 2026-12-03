import os
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    f1_score, recall_score, average_precision_score,
    roc_auc_score, mean_absolute_error,
)

PROC = "local_data/processed"
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

seg = pd.read_parquet(f"{PROC}/segments.parquet")
folds = pd.read_csv(f"{PROC}/folds.csv")
df = seg.merge(folds[["name", "seg_idx", "fold"]], on=["name", "seg_idx"], how="inner")
assert len(df) == len(seg), "Fold merge mismatch!"

# 25 valid features (trig_index & trig_hand dropped due to 100% NaN)
GROUPS = {
    "Head":       ["head_speed_mean", "head_speed_std", "head_speed_p95",
                   "head_ang_mean", "head_ang_std", "head_ang_p95"],
    "Camera":     ["cam_trans_mean", "cam_trans_std", "cam_trans_p95",
                   "cam_rot_mean", "cam_rot_std", "cam_rot_p95"],
    "Mismatch":   ["mm_trans_mean", "mm_trans_std", "mm_trans_p95",
                   "mm_rot_mean", "mm_rot_std", "mm_rot_p95"],
    "Controller": ["stick_mean", "stick_std", "stick_p95", "stick_active", "btn_rate"],
    "Context":    ["elapsed_min", "session"],
}
ALL_FEATS = [c for cols in GROUPS.values() for c in cols]
y_cls = df["at_risk"].values.astype(int)
y_reg = df["rating"].values.astype(float)
fold_arr = df["fold"].values

metrics_rows = []
oof_df = df[["name", "game", "participant", "session", "seg_idx", "elapsed_min", "rating", "at_risk", "fold"]].copy()

def eval_fold(exp, model, inp, f, y_c, p_c, y_r, p_r, thresh=0.5):
    pred_c = (p_c >= thresh).astype(int)
    metrics_rows.append(dict(
        experiment=exp, model=model, input=inp, fold=int(f),
        f1=f1_score(y_c, pred_c, zero_division=0),
        recall=recall_score(y_c, pred_c, zero_division=0),
        pr_auc=average_precision_score(y_c, p_c),
        roc_auc=roc_auc_score(y_c, p_c) if len(np.unique(p_c)) > 1 else 0.5,
        mae=mean_absolute_error(y_r, p_r),
    ))

# --- 1. Baselines ---
for f in range(5):
    tr, va = fold_arr != f, fold_arr == f
    eval_fold("Exp1_Main", "Always not at risk", "None", f,
              y_cls[va], np.zeros(va.sum()), y_reg[va], np.full(va.sum(), y_reg[tr].mean()))

p_et, r_et = np.zeros(len(df)), np.zeros(len(df))
for f in range(5):
    tr, va = fold_arr != f, fold_arr == f
    clf = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(class_weight="balanced", random_state=42))])
    reg = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))])
    clf.fit(df.loc[tr, ["elapsed_min"]], y_cls[tr])
    reg.fit(df.loc[tr, ["elapsed_min"]], y_reg[tr])
    p_et[va] = clf.predict_proba(df.loc[va, ["elapsed_min"]])[:, 1]
    r_et[va] = np.clip(reg.predict(df.loc[va, ["elapsed_min"]]), 1.0, 4.0)
    eval_fold("Exp1_Main", "Elapsed-time rule", "Time", f, y_cls[va], p_et[va], y_reg[va], r_et[va])
oof_df["prob_elapsed"] = p_et
oof_df["pred_rating_elapsed"] = r_et

# --- 2. Tabular ML Models (Exp 1) ---
def run_tabular(exp_name, model_name, input_desc, feat_cols, kind, collect_shap=False):
    oof_p = np.zeros(len(df))
    oof_r = np.zeros(len(df))
    oof_shap = np.zeros((len(df), len(feat_cols))) if collect_shap else None
    X_imp_all = np.zeros((len(df), len(feat_cols))) if collect_shap else None

    for f in range(5):
        tr, va = fold_arr != f, fold_arr == f
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(df.loc[tr, feat_cols])
        X_va = imp.transform(df.loc[va, feat_cols])

        if kind == "logreg":
            sc = StandardScaler()
            X_tr_s, X_va_s = sc.fit_transform(X_tr), sc.transform(X_va)
            clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
            reg = Ridge(alpha=10.0)
            clf.fit(X_tr_s, y_cls[tr]); reg.fit(X_tr_s, y_reg[tr])
            p, r = clf.predict_proba(X_va_s)[:, 1], reg.predict(X_va_s)
        elif kind == "rf":
            clf = RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=5,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )
            reg = RandomForestRegressor(
                n_estimators=300, max_depth=6, min_samples_leaf=5,
                random_state=42, n_jobs=-1,
            )
            clf.fit(X_tr, y_cls[tr]); reg.fit(X_tr, y_reg[tr])
            p, r = clf.predict_proba(X_va)[:, 1], reg.predict(X_va)
        elif kind == "xgb":
            spw = float((y_cls[tr] == 0).sum() / max((y_cls[tr] == 1).sum(), 1))
            clf = xgb.XGBClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss",
            )
            reg = xgb.XGBRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                random_state=42, n_jobs=-1,
            )
            clf.fit(X_tr, y_cls[tr]); reg.fit(X_tr, y_reg[tr])
            p, r = clf.predict_proba(X_va)[:, 1], reg.predict(X_va)
            if collect_shap:
                dva = xgb.DMatrix(X_va, feature_names=feat_cols)
                oof_shap[va] = clf.get_booster().predict(dva, pred_contribs=True)[:, :-1]
                X_imp_all[va] = X_va

        r = np.clip(r, 1.0, 4.0)
        oof_p[va], oof_r[va] = p, r
        eval_fold(exp_name, model_name, input_desc, f, y_cls[va], p, y_reg[va], r)
    return oof_p, oof_r, oof_shap, X_imp_all

for name, key, do_shap in [
    ("Logistic Regression", "logreg", False),
    ("Random Forest", "rf", False),
    ("XGBoost", "xgb", True),
]:
    p, r, sh, x_imp = run_tabular("Exp1_Main", name, "25 Features", ALL_FEATS, key, collect_shap=do_shap)
    oof_df[f"prob_{key}"] = p
    oof_df[f"pred_rating_{key}"] = r
    if do_shap:
        shap_vals, X_shap_imp = sh, x_imp

# --- 3. Exp 2 (Mismatch Ablation) & Exp 3 (Leave-One-Group-Out) on XGBoost ---
no_mm = [c for c in ALL_FEATS if c not in GROUPS["Mismatch"]]
run_tabular("Exp2_Mismatch", "XGBoost (No Mismatch)", "19 Features", no_mm, "xgb")

for grp_name, grp_cols in GROUPS.items():
    sub_feats = [c for c in ALL_FEATS if c not in grp_cols]
    run_tabular("Exp3_GroupAblation", f"XGBoost (-{grp_name})", f"Drop {grp_name}", sub_feats, "xgb")

# --- 4. Save Outputs ---
met = pd.DataFrame(metrics_rows)
met.to_csv("results/metrics.csv", index=False)
oof_df.to_parquet("results/oof_ml.parquet", index=False)

shap_df = pd.DataFrame(shap_vals, columns=ALL_FEATS)
shap_df.insert(0, "seg_idx", df["seg_idx"].values)
shap_df.insert(0, "name", df["name"].values)
shap_df.to_parquet("results/oof_shap.parquet", index=False)

# --- 5. Print Summary Tables ---
for exp_name in ["Exp1_Main", "Exp2_Mismatch", "Exp3_GroupAblation"]:
    print(f"\n=== {exp_name} (5-fold Participant-Grouped CV) ===")
    sub = met[met["experiment"] == exp_name]
    summary = sub.groupby(["model", "input"], sort=False)[["f1", "recall", "pr_auc", "roc_auc", "mae"]].agg(["mean", "std"])
    for (m, inp), row in summary.iterrows():
        print(
            f"  {m:24s} | F1 {row[('f1','mean')]:.3f}±{row[('f1','std')]:.3f} | "
            f"Rec {row[('recall','mean')]:.3f}±{row[('recall','std')]:.3f} | "
            f"PR-AUC {row[('pr_auc','mean')]:.3f}±{row[('pr_auc','std')]:.3f} | "
            f"ROC {row[('roc_auc','mean')]:.3f} | MAE {row[('mae','mean')]:.3f}"
        )

# Game-level comfort rating agreement (XGBoost OOF)
print("\n=== Game-Level Mean Rating: Actual vs XGBoost OOF ===")
g_cmp = oof_df.groupby("game").agg(
    actual_rating=("rating", "mean"),
    pred_rating=("pred_rating_xgb", "mean"),
    actual_risk=("at_risk", "mean"),
    pred_risk=("prob_xgb", "mean"),
).sort_values("actual_risk")
print(g_cmp.round(3))
print(f"Game-level Pearson r (rating): {g_cmp['actual_rating'].corr(g_cmp['pred_rating']):.3f} | "
      f"(risk): {g_cmp['actual_risk'].corr(g_cmp['pred_risk']):.3f}")

# --- 6. Figures (Exp 4 SHAP & Exp 3 Ablation) ---
X_shap_df = pd.DataFrame(X_shap_imp, columns=ALL_FEATS)
plt.figure(figsize=(8, 5.5))
shap.summary_plot(shap_vals, X_shap_df, max_display=12, show=False)
plt.title("XGBoost Out-of-Fold SHAP Feature Importance (Top 12)")
plt.tight_layout()
plt.savefig("figures/fig_shap_summary.png", dpi=200, bbox_inches="tight")
plt.close()

# Top-10 mean |SHAP| printed for quick inspection
mean_abs_shap = pd.Series(np.abs(shap_vals).mean(axis=0), index=ALL_FEATS).sort_values(ascending=False)
print("\n=== Top 10 Features by Mean |SHAP| (XGBoost OOF) ===")
print(mean_abs_shap.head(10).round(4))

# Ablation bar chart
full_pr = met[(met["experiment"] == "Exp1_Main") & (met["model"] == "XGBoost")]["pr_auc"].mean()
ab_means = met[met["experiment"] == "Exp3_GroupAblation"].groupby("model")["pr_auc"].mean().sort_values()
ab_df = pd.concat([ab_means, pd.Series({"XGBoost (Full)": full_pr})])
plt.figure(figsize=(7.5, 4))
colors = ["#d9534f" if k != "XGBoost (Full)" else "#2b6cb0" for k in ab_df.index]
ab_df.plot(kind="barh", color=colors)
plt.axvline(full_pr, color="#2b6cb0", linestyle="--", linewidth=1)
plt.xlabel("5-Fold Participant-Grouped PR-AUC")
plt.title("Feature Group Ablation (XGBoost)")
plt.xlim(max(0, ab_df.min() - 0.05), min(1.0, ab_df.max() + 0.05))
plt.tight_layout()
plt.savefig("figures/fig_ablation.png", dpi=200, bbox_inches="tight")
plt.close()

print("\nSaved results/metrics.csv, results/oof_ml.parquet, results/oof_shap.parquet, and figures/.")
