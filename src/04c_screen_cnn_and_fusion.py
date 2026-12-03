import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score, recall_score, average_precision_score,
    roc_auc_score, mean_absolute_error,
)

PROC = "local_data/processed"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

seg = pd.read_parquet(f"{PROC}/segments.parquet")
folds = pd.read_csv(f"{PROC}/folds.csv")
scr_feat = pd.read_parquet(f"{PROC}/screen_features.parquet")

df = (
    seg.merge(folds[["name", "seg_idx", "fold"]], on=["name", "seg_idx"], how="inner")
       .merge(scr_feat, on=["name", "seg_idx"], how="inner")
       .sort_values(["name", "seg_idx"])
       .reset_index(drop=True)
)
assert len(df) == len(seg), f"Merge mismatch: {len(df)} vs {len(seg)}"

# Build causal features + screen tabular features
df["vection_trans"] = df["cam_trans_mean"] - df["head_speed_mean"]
df["vection_rot"] = df["cam_rot_mean"] - df["head_ang_mean"]
df["cam_head_ratio"] = df["cam_trans_mean"] / (df["head_speed_mean"] + 0.05)
g = df.groupby("name", sort=False)
for col, out_col in [
    ("cam_trans_mean", "cum_cam_trans_mean"), ("cam_rot_mean", "cum_cam_rot_mean"),
    ("mm_trans_mean", "cum_mm_trans_mean"),   ("mm_rot_mean", "cum_mm_rot_mean"),
    ("vection_trans", "cum_vection_trans"),   ("stick_active", "cum_stick_active"),
    ("frame_diff_mean", "cum_frame_diff_mean"), ("optflow_mean", "cum_optflow_mean"),
]:
    df[out_col] = g[col].expanding().mean().reset_index(level=0, drop=True)
for col, out_col in [
    ("stick_active", "cum_stick_dose"), ("mm_trans_mean", "cum_mm_trans_dose"),
    ("mm_rot_mean", "cum_mm_rot_dose"), ("cam_rot_mean", "cum_cam_rot_dose"),
    ("optflow_mean", "cum_optflow_dose"),
]:
    df[out_col] = g[col].transform(lambda s: s.fillna(0.0).cumsum())

# Load per-session sensor + screen tensors (keep uint8 screen in CPU RAM ~73 MB)
sess_data = {}
for name, grp in df.groupby("name", sort=False):
    xs = np.load(f"{PROC}/sessions/{name}.npy").astype(np.float32)
    xs = np.clip(np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0), -50.0, 50.0)
    xv = np.load(f"{PROC}/screen/{name}.npy")   # (T_seg, 16, 64, 64) uint8
    assert xs.shape[0] == len(grp) == xv.shape[0], f"Shape mismatch in {name}"
    sess_data[name] = dict(
        X_sens=xs,
        X_scr=xv,
        t_min=(grp["elapsed_min"].values.astype(np.float32) / 15.0),
        y_cls=grp["at_risk"].values.astype(np.float32),
        y_reg=grp["rating"].values.astype(np.float32),
        idx=grp.index.values,
        fold=int(grp["fold"].iloc[0]),
        game=grp["game"].iloc[0],
        pid=int(grp["participant"].iloc[0]),
    )
all_names = list(sess_data.keys())

# --- Models ---
class SmallScreenEncoder(nn.Module):
    """4-layer 2D CNN from scratch on 64x64 grayscale frame differences."""
    def __init__(self, emb_dim=32, drop=0.35):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),   # 32x32
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),  # 16x16
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.ReLU(),  # 8x8
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),  # 4x4
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(128, emb_dim), nn.ReLU())

    def forward(self, x_scr):
        # x_scr: (T_seg, 16, 64, 64) float32 in [0, 1]
        T, K, H, W = x_scr.shape
        f = self.conv(x_scr.reshape(T * K, 1, H, W)).reshape(T, K, 64)
        pooled = torch.cat([f.mean(dim=1), f.amax(dim=1)], dim=-1)  # (T, 128)
        return self.proj(pooled)                                     # (T, emb_dim)

class SmallScreenCNN(nn.Module):
    def __init__(self, emb_dim=32, drop=0.35):
        super().__init__()
        self.enc = SmallScreenEncoder(emb_dim=emb_dim, drop=drop)
        self.sess_gru = nn.GRU(emb_dim + 1, 24, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.cls_head = nn.Linear(24, 1)
        self.reg_head = nn.Linear(24, 1)

    def forward(self, x_sens, x_scr, t_min):
        v = self.enc(x_scr)
        s_in = torch.cat([v, t_min.unsqueeze(-1)], dim=-1).unsqueeze(0)
        h, _ = self.sess_gru(s_in)
        h = self.drop(h.squeeze(0))
        return self.cls_head(h).squeeze(-1), 1.0 + 3.0 * torch.sigmoid(self.reg_head(h).squeeze(-1))

class SensorScreenFusion(nn.Module):
    """Joint Sensor (GRU) + Screen (4-layer CNN) causal session fusion."""
    def __init__(self, in_ch=8, s_dim=24, v_dim=24, drop=0.35):
        super().__init__()
        self.min_gru = nn.GRU(in_ch, s_dim, num_layers=1, batch_first=True)
        self.scr_enc = SmallScreenEncoder(emb_dim=v_dim, drop=drop)
        self.s_norm = nn.LayerNorm(s_dim)
        self.v_norm = nn.LayerNorm(v_dim)
        self.sess_gru = nn.GRU(s_dim + v_dim + 1, 32, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.cls_head = nn.Linear(32, 1)
        self.reg_head = nn.Linear(32, 1)

    def forward(self, x_sens, x_scr, t_min):
        x_ds = F.avg_pool1d(x_sens.transpose(1, 2), kernel_size=6, stride=6).transpose(1, 2)
        m_out, _ = self.min_gru(x_ds)
        s_emb = self.s_norm(m_out.mean(dim=1))
        v_emb = self.v_norm(self.scr_enc(x_scr))
        # Modality dropout during training prevents one branch from dominating
        if self.training:
            r = random.random()
            if r < 0.15:
                v_emb = torch.zeros_like(v_emb)
            elif r < 0.30:
                s_emb = torch.zeros_like(s_emb)
        fused = torch.cat([s_emb, v_emb, t_min.unsqueeze(-1)], dim=-1).unsqueeze(0)
        h, _ = self.sess_gru(fused)
        h = self.drop(h.squeeze(0))
        return self.cls_head(h).squeeze(-1), 1.0 + 3.0 * torch.sigmoid(self.reg_head(h).squeeze(-1))

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def train_predict_net(model_cls, train_names, val_names, seeds=(42, 43, 44), epochs=25):
    all_tr = np.concatenate([sess_data[n]["X_sens"] for n in train_names], axis=0)
    mu = all_tr.mean(axis=(0, 1), keepdims=True)
    sd = all_tr.std(axis=(0, 1), keepdims=True) + 1e-6

    y_tr_all = np.concatenate([sess_data[n]["y_cls"] for n in train_names])
    pos_w = float((y_tr_all == 0).sum() / max((y_tr_all == 1).sum(), 1))

    sens_norm = {
        n: np.clip((sess_data[n]["X_sens"] - mu) / sd, -5.0, 5.0).astype(np.float32)
        for n in train_names + val_names
    }
    prob_acc = {n: np.zeros(len(sess_data[n]["idx"]), dtype=np.float64) for n in val_names}
    reg_acc  = {n: np.zeros(len(sess_data[n]["idx"]), dtype=np.float64) for n in val_names}

    for s in seeds:
        seed_all(s)
        model = model_cls().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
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
                xs = torch.tensor(sens_norm[n], device=device)
                xv = torch.tensor(sess_data[n]["X_scr"], dtype=torch.float32, device=device) / 255.0
                tm = torch.tensor(sess_data[n]["t_min"], device=device)
                yc = torch.tensor(sess_data[n]["y_cls"], device=device)
                yr = torch.tensor(sess_data[n]["y_reg"], device=device)
                logit, pr = model(xs, xv, tm)
                loss = (bce(logit, yc) + 0.5 * huber(pr, yr)) / accum
                loss.backward()
                if (i + 1) % accum == 0 or (i + 1) == len(order):
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); opt.zero_grad()
            sched.step()

        model.eval()
        with torch.no_grad():
            for n in val_names:
                xs = torch.tensor(sens_norm[n], device=device)
                xv = torch.tensor(sess_data[n]["X_scr"], dtype=torch.float32, device=device) / 255.0
                tm = torch.tensor(sess_data[n]["t_min"], device=device)
                logit, pr = model(xs, xv, tm)
                prob_acc[n] += torch.sigmoid(logit).cpu().numpy() / len(seeds)
                reg_acc[n]  += pr.cpu().numpy() / len(seeds)

    return prob_acc, reg_acc

def metric_dict(exp, model, inp, split_name, y_c, p_c, y_r, p_r):
    pred_c = (p_c >= 0.5).astype(int)
    has_both = len(np.unique(y_c)) > 1
    return dict(
        experiment=exp, model=model, input=inp, split=str(split_name),
        f1=f1_score(y_c, pred_c, zero_division=0),
        recall=recall_score(y_c, pred_c, zero_division=0),
        pr_auc=average_precision_score(y_c, p_c) if has_both else np.nan,
        roc_auc=roc_auc_score(y_c, p_c) if (has_both and len(np.unique(p_c)) > 1) else 0.5,
        mae=mean_absolute_error(y_r, p_r),
    )

# --- 1. 5-Fold CV & RQ3 Holdout for Screen CNN and Sensor+Screen Fusion ---
new_rows = []
oof_all = pd.read_parquet("results/oof_all.parquet")

for m_name, m_inp, m_cls, col_key in [
    ("Small Screen CNN",     "Frame Diffs (16x64x64) + Time", SmallScreenCNN,     "screen_cnn"),
    ("Sensor+Screen Fusion", "Raw Seq + Frame Diffs + Time",  SensorScreenFusion, "fusion"),
]:
    print(f"\nTraining {m_name} (5-Fold CV)...")
    cv_rows = []
    oof_p, oof_r = np.zeros(len(df)), np.zeros(len(df))
    for f in range(5):
        tr_n = [n for n in all_names if sess_data[n]["fold"] != f]
        va_n = [n for n in all_names if sess_data[n]["fold"] == f]
        p_map, r_map = train_predict_net(m_cls, tr_n, va_n)
        for n in va_n:
            idx = sess_data[n]["idx"]
            oof_p[idx], oof_r[idx] = p_map[n], r_map[n]
        va_m = (df["fold"].values == f)
        cv_rows.append(metric_dict("Exp1_Main", m_name, m_inp, f,
                                   df.loc[va_m, "at_risk"].values, oof_p[va_m],
                                   df.loc[va_m, "rating"].values, oof_r[va_m]))
    oof_all[f"prob_{col_key}"] = oof_p
    oof_all[f"pred_rating_{col_key}"] = oof_r
    mc = pd.DataFrame(cv_rows)
    print(
        f"  Exp1 CV  | {m_name:22s} | F1 {mc['f1'].mean():.3f}+/-{mc['f1'].std():.3f} | "
        f"Rec {mc['recall'].mean():.3f} | PR-AUC {mc['pr_auc'].mean():.3f}+/-{mc['pr_auc'].std():.3f} | "
        f"ROC {mc['roc_auc'].mean():.3f} | MAE {mc['mae'].mean():.3f}"
    )

    print(f"Training {m_name} (Pool-Safe 10-Game RQ3 Holdout)...")
    rq_rows = []
    for game in sorted(df["game"].unique()):
        te_pids = set(df.loc[df["game"] == game, "participant"])
        tr_n = [n for n in all_names if sess_data[n]["pid"] not in te_pids]
        te_n = [n for n in all_names if sess_data[n]["game"] == game]
        p_map, r_map = train_predict_net(m_cls, tr_n, te_n)
        pg = np.concatenate([p_map[n] for n in te_n])
        rg = np.concatenate([r_map[n] for n in te_n])
        yc = np.concatenate([sess_data[n]["y_cls"] for n in te_n])
        yr = np.concatenate([sess_data[n]["y_reg"] for n in te_n])
        rq_rows.append(metric_dict("Exp5_RQ3_Holdout", m_name, m_inp, game, yc, pg, yr, rg))
    mr = pd.DataFrame(rq_rows)
    print(
        f"  Exp5 RQ3 | {m_name:22s} | F1 {mr['f1'].mean():.3f}+/-{mr['f1'].std():.3f} | "
        f"Rec {mr['recall'].mean():.3f} | PR-AUC {mr['pr_auc'].mean():.3f}+/-{mr['pr_auc'].std():.3f} | "
        f"ROC {mr['roc_auc'].mean():.3f} | MAE {mr['mae'].mean():.3f}"
    )
    new_rows.extend(cv_rows + rq_rows)

# --- 2. Tabular XGBoost (-Head + Screen OpenCV features) for Exp 3 ---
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
xgb_scr_rows = []
for f in range(5):
    va = (df["fold"].values == f); tr = ~va
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(df.loc[tr, FEATS_NO_HEAD_PLUS_SCREEN])
    X_va = imp.transform(df.loc[va, FEATS_NO_HEAD_PLUS_SCREEN])
    y_tr_c, y_tr_r = df.loc[tr, "at_risk"].values, df.loc[tr, "rating"].values
    spw = float((y_tr_c == 0).sum() / max((y_tr_c == 1).sum(), 1))
    clf = xgb.XGBClassifier(
        n_estimators=120, max_depth=2, min_child_weight=12, learning_rate=0.03,
        subsample=0.75, colsample_bytree=0.6, reg_lambda=10.0, reg_alpha=1.0,
        scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss",
    ).fit(X_tr, y_tr_c)
    reg = xgb.XGBRegressor(
        n_estimators=120, max_depth=2, min_child_weight=12, learning_rate=0.03,
        subsample=0.75, colsample_bytree=0.6, reg_lambda=10.0, reg_alpha=1.0,
        random_state=42, n_jobs=-1,
    ).fit(X_tr, y_tr_r)
    xgb_scr_rows.append(metric_dict(
        "Exp3_GroupAblation", "XGBoost (-Head +Screen)", "41 Feats (+OpenCV)", f,
        df.loc[va, "at_risk"].values, clf.predict_proba(X_va)[:, 1],
        df.loc[va, "rating"].values, np.clip(reg.predict(X_va), 1.0, 4.0),
    ))
mx = pd.DataFrame(xgb_scr_rows)
print(
    f"\nExp3 Tabular | XGBoost (-Head +Screen) | F1 {mx['f1'].mean():.3f}+/-{mx['f1'].std():.3f} | "
    f"PR-AUC {mx['pr_auc'].mean():.3f}+/-{mx['pr_auc'].std():.3f} | ROC {mx['roc_auc'].mean():.3f} | MAE {mx['mae'].mean():.3f}"
)
new_rows.extend(xgb_scr_rows)

# Save updated OOF and metrics_all.csv
oof_all.to_parquet("results/oof_all.parquet", index=False)
met = pd.read_csv("results/metrics_all.csv")
met["split"] = met["split"].astype(str)
met = pd.concat([met, pd.DataFrame(new_rows)], ignore_index=True).drop_duplicates(
    subset=["experiment", "model", "split"], keep="last"
)
met.to_csv("results/metrics_all.csv", index=False)
print("\nAll multimodal results saved to results/metrics_all.csv and results/oof_all.parquet.")
