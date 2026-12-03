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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    f1_score, recall_score, average_precision_score,
    roc_auc_score, mean_absolute_error,
)

PROC = "local_data/processed"
seg = pd.read_parquet(f"{PROC}/segments.parquet")
folds = pd.read_csv(f"{PROC}/folds.csv")
df = seg.merge(folds[["name", "seg_idx", "fold"]], on=["name", "seg_idx"], how="inner")
df = df.sort_values(["name", "seg_idx"]).reset_index(drop=True)

# --- Strictly causal cumulative & signed vection features (computed per session, 1..t only) ---
df["vection_trans"] = df["cam_trans_mean"] - df["head_speed_mean"]
df["vection_rot"] = df["cam_rot_mean"] - df["head_ang_mean"]
df["cam_head_ratio"] = df["cam_trans_mean"] / (df["head_speed_mean"] + 0.05)

g = df.groupby("name", sort=False)
for col, out_col in [
    ("head_speed_mean", "cum_head_speed_mean"),
    ("cam_trans_mean",  "cum_cam_trans_mean"),
    ("cam_rot_mean",    "cum_cam_rot_mean"),
    ("mm_trans_mean",   "cum_mm_trans_mean"),
    ("mm_rot_mean",     "cum_mm_rot_mean"),
    ("vection_trans",   "cum_vection_trans"),
    ("stick_active",    "cum_stick_active"),
]:
    df[out_col] = g[col].expanding().mean().reset_index(level=0, drop=True)

# Cumulative exposure "dose" = integrated motion/locomotion over elapsed minutes
for col, out_col in [
    ("stick_active",  "cum_stick_dose"),
    ("mm_trans_mean", "cum_mm_trans_dose"),
    ("mm_rot_mean",   "cum_mm_rot_dose"),
    ("cam_rot_mean",  "cum_cam_rot_dose"),
]:
    df[out_col] = g[col].transform(lambda s: s.fillna(0.0).cumsum())

GROUPS = {
    "Head":       ["head_speed_mean", "head_speed_std", "head_speed_p95",
                   "head_ang_mean", "head_ang_std", "head_ang_p95", "cum_head_speed_mean"],
    "Camera":     ["cam_trans_mean", "cam_trans_std", "cam_trans_p95",
                   "cam_rot_mean", "cam_rot_std", "cam_rot_p95",
                   "cum_cam_trans_mean", "cum_cam_rot_mean", "cum_cam_rot_dose"],
    "Mismatch":   ["mm_trans_mean", "mm_trans_std", "mm_trans_p95",
                   "mm_rot_mean", "mm_rot_std", "mm_rot_p95",
                   "vection_trans", "vection_rot", "cam_head_ratio",
                   "cum_mm_trans_mean", "cum_mm_rot_mean", "cum_vection_trans",
                   "cum_mm_trans_dose", "cum_mm_rot_dose"],
    "Controller": ["stick_mean", "stick_std", "stick_p95", "stick_active", "btn_rate",
                   "cum_stick_active", "cum_stick_dose"],
    "Context":    ["elapsed_min", "session"],
}
ALL_FEATS = [c for cols in GROUPS.values() for c in cols]
y_cls = df["at_risk"].values.astype(int)
y_reg = df["rating"].values.astype(float)
fold_arr = df["fold"].values

metrics_rows = []
oof_df = df[["name", "game", "participant", "session", "seg_idx", "elapsed_min", "rating", "at_risk", "fold"]].copy()

def eval_fold(exp, model, inp, f, y_c, p_c, y_r, p_r):
    pred_c = (p_c >= 0.5).astype(int)
    metrics_rows.append(dict(
        experiment=exp, model=model, input=inp, fold=int(f),
        f1=f1_score(y_c, pred_c, zero_division=0),
        recall=recall_score(y_c, pred_c, zero_division=0),
        pr_auc=average_precision_score(y_c, p_c),
        roc_auc=roc_auc_score(y_c, p_c) if len(np.unique(p_c)) > 1 else 0.5,
        mae=mean_absolute_error(y_r, p_r),
    ))

# Baselines
for f in range(5):
    tr, va = fold_arr != f, fold_arr == f
    eval_fold("Exp1_Main", "Always not at risk", "None", f,
              y_cls[va], np.zeros(va.sum()), y_reg[va], np.full(va.sum(), y_reg[tr].mean()))
    sc = StandardScaler()
    X_tr_e = sc.fit_transform(df.loc[tr, ["elapsed_min"]])
    X_va_e = sc.transform(df.loc[va, ["elapsed_min"]])
    clf = LogisticRegression(class_weight="balanced", random_state=42).fit(X_tr_e, y_cls[tr])
    reg = Ridge(alpha=1.0).fit(X_tr_e, y_reg[tr])
    eval_fold("Exp1_Main", "Elapsed-time rule", "Time", f,
              y_cls[va], clf.predict_proba(X_va_e)[:, 1], y_reg[va], np.clip(reg.predict(X_va_e), 1.0, 4.0))

def run_tabular(exp_name, model_name, input_desc, feat_cols, kind, collect_shap=False):
    oof_p, oof_r = np.zeros(len(df)), np.zeros(len(df))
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
            clf = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced", random_state=42)
            reg = Ridge(alpha=100.0)
            clf.fit(X_tr_s, y_cls[tr]); reg.fit(X_tr_s, y_reg[tr])
            p, r = clf.predict_proba(X_va_s)[:, 1], reg.predict(X_va_s)
        elif kind == "rf":
            clf = RandomForestClassifier(
                n_estimators=400, max_depth=4, min_samples_leaf=10,
                max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=-1,
            )
            reg = RandomForestRegressor(
                n_estimators=400, max_depth=4, min_samples_leaf=10,
                max_features="sqrt", random_state=42, n_jobs=-1,
            )
            clf.fit(X_tr, y_cls[tr]); reg.fit(X_tr, y_reg[tr])
            p, r = clf.predict_proba(X_va)[:, 1], reg.predict(X_va)
        elif kind == "xgb":
            spw = float((y_cls[tr] == 0).sum() / max((y_cls[tr] == 1).sum(), 1))
            clf = xgb.XGBClassifier(
                n_estimators=120, max_depth=2, min_child_weight=12, learning_rate=0.03,
                subsample=0.75, colsample_bytree=0.6, reg_lambda=10.0, reg_alpha=1.0,
                scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss",
            )
            reg = xgb.XGBRegressor(
                n_estimators=120, max_depth=2, min_child_weight=12, learning_rate=0.03,
                subsample=0.75, colsample_bytree=0.6, reg_lambda=10.0, reg_alpha=1.0,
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
    p, r, sh, x_imp = run_tabular("Exp1_Main", name, f"{len(ALL_FEATS)} Feats (Cum+Vec)", ALL_FEATS, key, collect_shap=do_shap)
    oof_df[f"prob_{key}"] = p
    oof_df[f"pred_rating_{key}"] = r
    if do_shap:
        shap_vals, X_shap_imp = sh, x_imp

# Exp 2 & Exp 3 on regularized XGBoost
no_mm = [c for c in ALL_FEATS if c not in GROUPS["Mismatch"]]
run_tabular("Exp2_Mismatch", "XGBoost (No Mismatch)", "Drop Mismatch", no_mm, "xgb")
for grp_name, grp_cols in GROUPS.items():
    sub_feats = [c for c in ALL_FEATS if c not in grp_cols]
    run_tabular("Exp3_GroupAblation", f"XGBoost (-{grp_name})", f"Drop {grp_name}", sub_feats, "xgb")

met = pd.DataFrame(metrics_rows)
met.to_csv("results/metrics_ml_v2.csv", index=False)
oof_df.to_parquet("results/oof_ml_v2.parquet", index=False)

for exp_name in ["Exp1_Main", "Exp2_Mismatch", "Exp3_GroupAblation"]:
    print(f"\n=== {exp_name} (v2: Causal Cumulative + Vection + Regularized) ===")
    sub = met[met["experiment"] == exp_name]
    summary = sub.groupby(["model", "input"], sort=False)[["f1", "recall", "pr_auc", "roc_auc", "mae"]].agg(["mean", "std"])
    for (m, inp), row in summary.iterrows():
        print(
            f"  {m:24s} | F1 {row[('f1','mean')]:.3f}±{row[('f1','std')]:.3f} | "
            f"Rec {row[('recall','mean')]:.3f}±{row[('recall','std')]:.3f} | "
            f"PR-AUC {row[('pr_auc','mean')]:.3f}±{row[('pr_auc','std')]:.3f} | "
            f"ROC {row[('roc_auc','mean')]:.3f} | MAE {row[('mae','mean')]:.3f}"
        )

print("\n=== Game-Level Mean Rating: Actual vs XGBoost v2 OOF ===")
g_cmp = oof_df.groupby("game").agg(
    actual_rating=("rating", "mean"),
    pred_rating=("pred_rating_xgb", "mean"),
    actual_risk=("at_risk", "mean"),
    pred_risk=("prob_xgb", "mean"),
).sort_values("actual_risk")
print(g_cmp.round(3))
print(f"Game-level Pearson r (rating): {g_cmp['actual_rating'].corr(g_cmp['pred_rating']):.3f} | "
      f"(risk): {g_cmp['actual_risk'].corr(g_cmp['pred_risk']):.3f}")

mean_abs_shap = pd.Series(np.abs(shap_vals).mean(axis=0), index=ALL_FEATS).sort_values(ascending=False)
print("\n=== Top 10 Features by Mean |SHAP| (XGBoost v2 OOF) ===")
print(mean_abs_shap.head(10).round(4))
