import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    f1_score, recall_score, average_precision_score,
    roc_auc_score, mean_absolute_error,
)

PROC = "local_data/processed"
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

# --- 1. Load segments + locked folds + v2 causal features ---
seg = pd.read_parquet(f"{PROC}/segments.parquet")
folds = pd.read_csv(f"{PROC}/folds.csv")
df = seg.merge(folds[["name", "seg_idx", "fold"]], on=["name", "seg_idx"], how="inner")
df = df.sort_values(["name", "seg_idx"]).reset_index(drop=True)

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

for col, out_col in [
    ("stick_active",  "cum_stick_dose"),
    ("mm_trans_mean", "cum_mm_trans_dose"),
    ("mm_rot_mean",   "cum_mm_rot_dose"),
    ("cam_rot_mean",  "cum_cam_rot_dose"),
]:
    df[out_col] = g[col].transform(lambda s: s.fillna(0.0).cumsum())

FEATS_NO_HEAD = [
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
]

# Load per-session (T_seg, 420, 8) tensors aligned to df row indices
sess_data = {}
for name, grp in df.groupby("name", sort=False):
    X = np.load(f"{PROC}/sessions/{name}.npy").astype(np.float32)
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -50.0, 50.0)
    assert X.shape[0] == len(grp), f"Mismatch in {name}"
    sess_data[name] = dict(
        X=X,
        t_min=(grp["elapsed_min"].values.astype(np.float32) / 15.0),
        y_cls=grp["at_risk"].values.astype(np.float32),
        y_reg=grp["rating"].values.astype(np.float32),
        idx=grp.index.values,
        fold=int(grp["fold"].iloc[0]),
        game=grp["game"].iloc[0],
        pid=int(grp["participant"].iloc[0]),
    )

# --- 2. Causal Session-Aware GRU ---
class CausalSessionGRU(nn.Module):
    def __init__(self, in_ch=8, hidden=24, drop=0.3):
        super().__init__()
        self.min_gru = nn.GRU(in_ch, hidden, num_layers=1, batch_first=True)
        self.sess_gru = nn.GRU(hidden + 1, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.cls_head = nn.Linear(hidden, 1)
        self.reg_head = nn.Linear(hidden, 1)

    def forward(self, x_seq, t_min):
        # x_seq: (T_seg, 420, 8) -> downsample 6x to ~1 Hz (T_seg, 70, 8)
        x_ds = F.avg_pool1d(x_seq.transpose(1, 2), kernel_size=6, stride=6).transpose(1, 2)
        m_out, _ = self.min_gru(x_ds)               # (T_seg, 70, H)
        m_emb = m_out.mean(dim=1)                   # (T_seg, H)
        s_in = torch.cat([m_emb, t_min.unsqueeze(-1)], dim=-1).unsqueeze(0)  # (1, T_seg, H+1)
        s_out, _ = self.sess_gru(s_in)              # strictly causal across minutes
        h = self.drop(s_out.squeeze(0))             # (T_seg, H)
        logit = self.cls_head(h).squeeze(-1)
        pred_r = 1.0 + 3.0 * torch.sigmoid(self.reg_head(h).squeeze(-1))
        return logit, pred_r

def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def train_predict_gru(train_names, val_names, seeds=(42, 43, 44), epochs=35):
    # Fit channel normalization on training sessions only
    all_tr = np.concatenate([sess_data[n]["X"] for n in train_names], axis=0)
    mu = all_tr.mean(axis=(0, 1), keepdims=True)
    sd = all_tr.std(axis=(0, 1), keepdims=True) + 1e-6

    y_tr_all = np.concatenate([sess_data[n]["y_cls"] for n in train_names])
    pos_w = float((y_tr_all == 0).sum() / max((y_tr_all == 1).sum(), 1))

    # Pre-move normalized tensors to GPU
    norm_t = {}
    for n in train_names + val_names:
        xn = np.clip((sess_data[n]["X"] - mu) / sd, -5.0, 5.0)
        norm_t[n] = (
            torch.tensor(xn, dtype=torch.float32, device=device),
            torch.tensor(sess_data[n]["t_min"], dtype=torch.float32, device=device),
            torch.tensor(sess_data[n]["y_cls"], dtype=torch.float32, device=device),
            torch.tensor(sess_data[n]["y_reg"], dtype=torch.float32, device=device),
        )

    prob_acc = {n: np.zeros(len(sess_data[n]["idx"]), dtype=np.float64) for n in val_names}
    reg_acc  = {n: np.zeros(len(sess_data[n]["idx"]), dtype=np.float64) for n in val_names}

    for s in seeds:
        seed_all(s)
        model = CausalSessionGRU(in_ch=8, hidden=24, drop=0.3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
        huber = nn.SmoothL1Loss()

        accum = 8
        for _ in range(epochs):
            model.train()
            order = list(train_names)
            random.shuffle(order)
            opt.zero_grad()
            for i, n in enumerate(order):
                x, tm, yc, yr = norm_t[n]
                logit, pr = model(x, tm)
                loss = (bce(logit, yc) + 0.5 * huber(pr, yr)) / accum
                loss.backward()
                if (i + 1) % accum == 0 or (i + 1) == len(order):
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
            sched.step()

        model.eval()
        with torch.no_grad():
            for n in val_names:
                x, tm, _, _ = norm_t[n]
                logit, pr = model(x, tm)
                prob_acc[n] += torch.sigmoid(logit).cpu().numpy() / len(seeds)
                reg_acc[n]  += pr.cpu().numpy() / len(seeds)

    return prob_acc, reg_acc

def fit_predict_xgb(tr_mask, va_mask, feat_cols):
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(df.loc[tr_mask, feat_cols])
    X_va = imp.transform(df.loc[va_mask, feat_cols])
    y_tr_c = df.loc[tr_mask, "at_risk"].values.astype(int)
    y_tr_r = df.loc[tr_mask, "rating"].values.astype(float)
    spw = float((y_tr_c == 0).sum() / max((y_tr_c == 1).sum(), 1))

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
    clf.fit(X_tr, y_tr_c)
    reg.fit(X_tr, y_tr_r)
    dva = xgb.DMatrix(X_va, feature_names=feat_cols)
    sh = clf.get_booster().predict(dva, pred_contribs=True)[:, :-1]
    return clf.predict_proba(X_va)[:, 1], np.clip(reg.predict(X_va), 1.0, 4.0), sh

def metric_dict(exp, model, inp, fold_or_game, y_c, p_c, y_r, p_r):
    pred_c = (p_c >= 0.5).astype(int)
    has_both = len(np.unique(y_c)) > 1
    return dict(
        experiment=exp, model=model, input=inp, split=str(fold_or_game),
        f1=f1_score(y_c, pred_c, zero_division=0),
        recall=recall_score(y_c, pred_c, zero_division=0),
        pr_auc=average_precision_score(y_c, p_c) if has_both else np.nan,
        roc_auc=roc_auc_score(y_c, p_c) if (has_both and len(np.unique(p_c)) > 1) else 0.5,
        mae=mean_absolute_error(y_r, p_r),
    )

# --- 3. Exp 1 (5-Fold Participant-Grouped CV): Causal Session GRU & XGBoost (-Head) ---
print("\nRunning 5-Fold Participant-Grouped CV for Causal Session GRU & XGBoost (-Head)...")
gru_rows, xgb_nh_rows = [], []
oof_gru_p, oof_gru_r = np.zeros(len(df)), np.zeros(len(df))
oof_xgb_p, oof_xgb_r = np.zeros(len(df)), np.zeros(len(df))
oof_shap_nh = np.zeros((len(df), len(FEATS_NO_HEAD)))

all_names = list(sess_data.keys())
for f in range(5):
    tr_n = [n for n in all_names if sess_data[n]["fold"] != f]
    va_n = [n for n in all_names if sess_data[n]["fold"] == f]
    p_map, r_map = train_predict_gru(tr_n, va_n)
    for n in va_n:
        idx = sess_data[n]["idx"]
        oof_gru_p[idx] = p_map[n]
        oof_gru_r[idx] = r_map[n]

    va_mask = (df["fold"].values == f)
    tr_mask = ~va_mask
    gru_rows.append(metric_dict(
        "Exp1_Main", "Causal Session GRU", "Raw Seq (420x8) + Time", f,
        df.loc[va_mask, "at_risk"].values, oof_gru_p[va_mask],
        df.loc[va_mask, "rating"].values, oof_gru_r[va_mask],
    ))

    px, rx, sh = fit_predict_xgb(tr_mask, va_mask, FEATS_NO_HEAD)
    oof_xgb_p[va_mask], oof_xgb_r[va_mask], oof_shap_nh[va_mask] = px, rx, sh
    xgb_nh_rows.append(metric_dict(
        "Exp1_Main", "XGBoost (-Head)", "32 Feats (No Raw Head)", f,
        df.loc[va_mask, "at_risk"].values, px,
        df.loc[va_mask, "rating"].values, rx,
    ))

for label, rows in [("Causal Session GRU", gru_rows), ("XGBoost (-Head)", xgb_nh_rows)]:
    mdf = pd.DataFrame(rows)
    print(
        f"  {label:22s} | F1 {mdf['f1'].mean():.3f}+/-{mdf['f1'].std():.3f} | "
        f"Rec {mdf['recall'].mean():.3f}+/-{mdf['recall'].std():.3f} | "
        f"PR-AUC {mdf['pr_auc'].mean():.3f}+/-{mdf['pr_auc'].std():.3f} | "
        f"ROC {mdf['roc_auc'].mean():.3f} | MAE {mdf['mae'].mean():.3f}"
    )

# --- 4. Exp 5 (RQ3): Pool-Safe Leave-One-Game-Out Hold-Out ---
print("\nRunning Pool-Safe Leave-One-Game-Out Hold-Out (RQ3) across all 10 games...")
rq3_rows = []
rq3_game_summary = []

for game in sorted(df["game"].unique()):
    te_mask = (df["game"] == game).values
    te_pids = set(df.loc[te_mask, "participant"])
    tr_mask = (~df["participant"].isin(te_pids)).values
    assert len(set(df.loc[tr_mask, "participant"]) & te_pids) == 0, "Participant leak in RQ3!"

    # Elapsed-time rule
    sc = StandardScaler()
    X_tr_e = sc.fit_transform(df.loc[tr_mask, ["elapsed_min"]])
    X_te_e = sc.transform(df.loc[te_mask, ["elapsed_min"]])
    et_clf = LogisticRegression(class_weight="balanced", random_state=42).fit(X_tr_e, df.loc[tr_mask, "at_risk"])
    et_reg = Ridge(alpha=1.0).fit(X_tr_e, df.loc[tr_mask, "rating"])
    p_et = et_clf.predict_proba(X_te_e)[:, 1]
    r_et = np.clip(et_reg.predict(X_te_e), 1.0, 4.0)
    rq3_rows.append(metric_dict("Exp5_RQ3_Holdout", "Elapsed-time rule", "Time", game,
                                df.loc[te_mask, "at_risk"].values, p_et, df.loc[te_mask, "rating"].values, r_et))

    # XGBoost (-Head)
    p_x, r_x, _ = fit_predict_xgb(tr_mask, te_mask, FEATS_NO_HEAD)
    rq3_rows.append(metric_dict("Exp5_RQ3_Holdout", "XGBoost (-Head)", "32 Feats", game,
                                df.loc[te_mask, "at_risk"].values, p_x, df.loc[te_mask, "rating"].values, r_x))

    # Causal Session GRU
    tr_n = [n for n in all_names if sess_data[n]["pid"] not in te_pids]
    te_n = [n for n in all_names if sess_data[n]["game"] == game]
    p_map, r_map = train_predict_gru(tr_n, te_n, seeds=(42, 43, 44), epochs=35)
    p_g = np.concatenate([p_map[n] for n in te_n])
    r_g = np.concatenate([r_map[n] for n in te_n])
    yc_g = np.concatenate([sess_data[n]["y_cls"] for n in te_n])
    yr_g = np.concatenate([sess_data[n]["y_reg"] for n in te_n])
    rq3_rows.append(metric_dict("Exp5_RQ3_Holdout", "Causal Session GRU", "Raw Seq + Time", game,
                                yc_g, p_g, yr_g, r_g))

    rq3_game_summary.append(dict(
        game=game,
        actual_risk=float(df.loc[te_mask, "at_risk"].mean()),
        xgb_pred_risk=float(p_x.mean()),
        gru_pred_risk=float(p_g.mean()),
        actual_rating=float(df.loc[te_mask, "rating"].mean()),
        xgb_pred_rating=float(r_x.mean()),
        gru_pred_rating=float(r_g.mean()),
    ))

rq3_df = pd.DataFrame(rq3_rows)
print("\n=== Exp5_RQ3_Holdout Summary (Mean +/- Std across 10 Unseen Games) ===")
for m, sub in rq3_df.groupby("model", sort=False):
    print(
        f"  {m:22s} | F1 {sub['f1'].mean():.3f}+/-{sub['f1'].std():.3f} | "
        f"Rec {sub['recall'].mean():.3f}+/-{sub['recall'].std():.3f} | "
        f"PR-AUC {sub['pr_auc'].mean():.3f}+/-{sub['pr_auc'].std():.3f} | "
        f"ROC {sub['roc_auc'].mean():.3f} | MAE {sub['mae'].mean():.3f}"
    )

gs = pd.DataFrame(rq3_game_summary).sort_values("actual_risk")
print("\n=== Unseen-Game Comfort Prediction (RQ3 Hold-Out) ===")
print(gs.round(3).to_string(index=False))
print(
    f"RQ3 Game-Level Pearson r (risk): XGB={gs['actual_risk'].corr(gs['xgb_pred_risk']):.3f}, "
    f"GRU={gs['actual_risk'].corr(gs['gru_pred_risk']):.3f}"
)

# --- 5. Save merged OOF, SHAP (best), and metrics ---
oof_all = pd.read_parquet("results/oof_ml_v2.parquet")
oof_all["prob_xgb_nohead"] = oof_xgb_p
oof_all["pred_rating_xgb_nohead"] = oof_xgb_r
oof_all["prob_gru"] = oof_gru_p
oof_all["pred_rating_gru"] = oof_gru_r
oof_all.to_parquet("results/oof_all.parquet", index=False)

shap_best = pd.DataFrame(oof_shap_nh, columns=FEATS_NO_HEAD)
shap_best.insert(0, "seg_idx", df["seg_idx"].values)
shap_best.insert(0, "name", df["name"].values)
shap_best.to_parquet("results/oof_shap_nohead.parquet", index=False)

met_ml = pd.read_csv("results/metrics_ml_v2.csv").rename(columns={"fold": "split"})
met_ml["split"] = met_ml["split"].astype(str)
met_all = pd.concat([met_ml, pd.DataFrame(gru_rows), pd.DataFrame(xgb_nh_rows), rq3_df], ignore_index=True)
met_all.to_csv("results/metrics_all.csv", index=False)

# --- 6. Figures: Exp 5 (RQ3), Exp 6 (Case Study Timeline), Exp 7 (Threshold Curve) ---
# Fig A: RQ3 Per-Game ROC-AUC / PR-AUC
piv = rq3_df.pivot(index="split", columns="model", values="pr_auc").loc[gs["game"]]
ax = piv[["Elapsed-time rule", "XGBoost (-Head)", "Causal Session GRU"]].plot(
    kind="bar", figsize=(9.5, 4.2), width=0.78
)
ax.set_ylabel("Unseen-Game PR-AUC")
ax.set_xlabel("")
ax.set_title("RQ3: Pool-Safe Leave-One-Game-Out Performance (10 Unseen Games)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("figures/fig_rq3_game_holdout.png", dpi=200, bbox_inches="tight")
plt.close()

# Fig B: Exp 7 Threshold Trade-off (Missed Risky Segments vs False Alarms)
y_true = oof_all["at_risk"].values
p_best = oof_all["prob_gru"].values if pd.DataFrame(gru_rows)["pr_auc"].mean() >= pd.DataFrame(xgb_nh_rows)["pr_auc"].mean() else oof_all["prob_xgb_nohead"].values
best_name = "Causal Session GRU" if pd.DataFrame(gru_rows)["pr_auc"].mean() >= pd.DataFrame(xgb_nh_rows)["pr_auc"].mean() else "XGBoost (-Head)"
ths = np.linspace(0.15, 0.85, 71)
missed, fpr, f1s = [], [], []
for th in ths:
    pred = (p_best >= th).astype(int)
    fn_rate = 1.0 - recall_score(y_true, pred, zero_division=0)
    fp_rate = ((pred == 1) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)
    missed.append(fn_rate)
    fpr.append(fp_rate)
    f1s.append(f1_score(y_true, pred, zero_division=0))

plt.figure(figsize=(7.2, 4.2))
plt.plot(ths, missed, label="Missed Risky Segments (1 - Recall)", linewidth=2, color="#d9534f")
plt.plot(ths, fpr, label="False Alarm Rate (FPR)", linewidth=2, color="#f0ad4e")
plt.plot(ths, f1s, label="F1 Score", linewidth=2, color="#2b6cb0", linestyle="--")
best_th = ths[int(np.argmax(f1s))]
plt.axvline(best_th, color="gray", linestyle=":", label=f"Max F1 threshold ({best_th:.2f})")
plt.xlabel("Risk Probability Threshold")
plt.ylabel("Rate / Score")
plt.title(f"Exp 7: Operating-Point Trade-Off ({best_name}, 5-Fold OOF)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/fig_threshold_tradeoff.png", dpi=200, bbox_inches="tight")
plt.close()

# Fig C: Exp 6 Case Study Timeline (pick an escalating session with rating reaching >= 3)
sess_stats = oof_all.groupby("name").agg(
    rmin=("rating", "min"), rmax=("rating", "max"), n=("rating", "size"),
    corr=("prob_xgb_nohead", lambda s: np.corrcoef(s, oof_all.loc[s.index, "rating"])[0, 1] if s.std() > 0 else 0),
)
cands = sess_stats[(sess_stats["rmin"] == 1) & (sess_stats["rmax"] >= 3) & (sess_stats["n"] >= 10)]
case_name = cands["corr"].idxmax() if len(cands) else sess_stats["rmax"].idxmax()
sub_c = oof_all[oof_all["name"] == case_name].sort_values("elapsed_min")

fig, ax1 = plt.subplots(figsize=(8.0, 4.0))
ax1.plot(sub_c["elapsed_min"], sub_c["prob_xgb_nohead"], "o-", color="#2b6cb0", label="XGBoost (-Head) Risk Prob")
ax1.plot(sub_c["elapsed_min"], sub_c["prob_gru"], "s--", color="#2ca02c", label="Causal Session GRU Risk Prob")
ax1.axhline(0.5, color="gray", linestyle=":", linewidth=1)
ax1.set_xlabel("Elapsed Play Time (minutes)")
ax1.set_ylabel("Predicted Risk Probability")
ax1.set_ylim(0, 1.05)

ax2 = ax1.twinx()
ax2.step(sub_c["elapsed_min"], sub_c["rating"], where="mid", color="#d9534f", linewidth=2.2, alpha=0.85, label="Actual MS_rating (1-4)")
ax2.set_ylabel("Player Self-Reported MS_rating", color="#d9534f")
ax2.set_ylim(0.5, 4.5)
ax2.set_yticks([1, 2, 3, 4])

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)
plt.title(f"Exp 6: Session Risk Timeline Case Study ({case_name})")
plt.tight_layout()
plt.savefig("figures/fig_case_study_timeline.png", dpi=200, bbox_inches="tight")
plt.close()

print(f"\nSaved results/metrics_all.csv, results/oof_all.parquet, results/oof_shap_nohead.parquet")
print(f"Saved figures: fig_rq3_game_holdout.png, fig_threshold_tradeoff.png, fig_case_study_timeline.png (case: {case_name})")
