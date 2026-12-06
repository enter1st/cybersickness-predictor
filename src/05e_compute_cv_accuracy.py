import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

PROC = "local_data/processed"
oof = pd.read_parquet("results/oof_all.parquet")
folds = oof["fold"].values
y = oof["at_risk"].values.astype(int)

def fold_acc(p):
    accs = [accuracy_score(y[folds == f], (p[folds == f] >= 0.5).astype(int)) for f in range(5)]
    return np.mean(accs) * 100.0, np.std(accs, ddof=1) * 100.0

# Elapsed-time rule (5-fold OOF)
p_et = np.zeros(len(y))
for f in range(5):
    tr, va = folds != f, folds == f
    sc = StandardScaler()
    clf = LogisticRegression(class_weight="balanced", random_state=42).fit(
        sc.fit_transform(oof.loc[tr, ["elapsed_min"]]), y[tr]
    )
    p_et[va] = clf.predict_proba(sc.transform(oof.loc[va, ["elapsed_min"]]))[:, 1]

# XGBoost (-Head +Screen) (5-fold OOF)
df = (
    pd.read_parquet(f"{PROC}/segments.parquet")
      .merge(pd.read_csv(f"{PROC}/folds.csv")[["name", "seg_idx", "fold"]], on=["name", "seg_idx"])
      .merge(pd.read_parquet(f"{PROC}/screen_features.parquet"), on=["name", "seg_idx"])
      .sort_values(["name", "seg_idx"])
      .reset_index(drop=True)
)
df["vection_trans"] = df["cam_trans_mean"] - df["head_speed_mean"]
df["vection_rot"] = df["cam_rot_mean"] - df["head_ang_mean"]
df["cam_head_ratio"] = df["cam_trans_mean"] / (df["head_speed_mean"] + 0.05)

g = df.groupby("name", sort=False)
for c, oc in [
    ("cam_trans_mean", "cum_cam_trans_mean"), ("cam_rot_mean", "cum_cam_rot_mean"),
    ("mm_trans_mean", "cum_mm_trans_mean"), ("mm_rot_mean", "cum_mm_rot_mean"),
    ("vection_trans", "cum_vection_trans"), ("stick_active", "cum_stick_active"),
    ("frame_diff_mean", "cum_frame_diff_mean"), ("optflow_mean", "cum_optflow_mean"),
]:
    df[oc] = g[c].expanding().mean().reset_index(level=0, drop=True)

for c, oc in [
    ("stick_active", "cum_stick_dose"), ("mm_trans_mean", "cum_mm_trans_dose"),
    ("mm_rot_mean", "cum_mm_rot_dose"), ("cam_rot_mean", "cum_cam_rot_dose"),
    ("optflow_mean", "cum_optflow_dose"),
]:
    df[oc] = g[c].transform(lambda s: s.fillna(0.0).cumsum())

FEATS_NO_HEAD_PLUS_SCREEN = [
    "cam_trans_mean", "cam_trans_std", "cam_trans_p95",
    "cam_rot_mean", "cam_rot_std", "cam_rot_p95",
    "cum_cam_trans_mean", "cum_cam_rot_mean", "cum_cam_rot_dose",
    "mm_trans_mean", "mm_trans_std", "mm_trans_p95",
    "mm_rot_mean", "mm_rot_std", "mm_rot_p95",
    "vection_trans", "vection_rot", "cam_head_ratio",
    "cum_mm_trans_mean", "cum_mm_rot_mean", "cum_vection_trans",
    "cum_mm_trans_dose", "cum_mm_rot_dose",
    "stick_mean", "stick_std", "stick_p95", "stick_active", "btn_rate",
    "cum_stick_active", "cum_stick_dose",
    "elapsed_min", "session",
    "frame_diff_mean", "frame_diff_std", "frame_diff_p95",
    "optflow_mean", "optflow_std", "optflow_p95",
    "cum_frame_diff_mean", "cum_optflow_mean", "cum_optflow_dose",
]

p_scr = np.zeros(len(df))
for f in range(5):
    tr, va = df["fold"].values != f, df["fold"].values == f
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(df.loc[tr, FEATS_NO_HEAD_PLUS_SCREEN])
    X_va = imp.transform(df.loc[va, FEATS_NO_HEAD_PLUS_SCREEN])
    yc = df.loc[tr, "at_risk"].values
    spw = float((yc == 0).sum() / max((yc == 1).sum(), 1))
    clf = xgb.XGBClassifier(
        n_estimators=120, max_depth=2, min_child_weight=12, learning_rate=0.03,
        subsample=0.75, colsample_bytree=0.6, reg_lambda=10.0, reg_alpha=1.0,
        scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss",
    ).fit(X_tr, yc)
    p_scr[va] = clf.predict_proba(X_va)[:, 1]

print("=== Exp 1: 5-Fold Participant-Grouped CV Accuracy (@ threshold 0.50) ===")
for label, probs in [
    ("Always not at risk", np.zeros(len(y))),
    ("Elapsed-time rule", p_et),
    ("Logistic Regression", oof["prob_logreg"].values),
    ("Random Forest", oof["prob_rf"].values),
    ("XGBoost (Full)", oof["prob_xgb"].values),
    ("XGBoost (-Head)", oof["prob_xgb_nohead"].values),
    ("XGBoost (-Head +Screen)", p_scr),
    ("1D-CNN", oof["prob_1dcnn"].values),
]:
    m, s = fold_acc(probs)
    print(f"  {label:25s}: {m:.1f}% +/- {s:.1f}%")
