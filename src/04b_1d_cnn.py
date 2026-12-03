import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score, recall_score, average_precision_score,
    roc_auc_score, mean_absolute_error,
)

PROC = "local_data/processed"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

seg = pd.read_parquet(f"{PROC}/segments.parquet")
folds = pd.read_csv(f"{PROC}/folds.csv")
df = seg.merge(folds[["name", "seg_idx", "fold"]], on=["name", "seg_idx"], how="inner")
df = df.sort_values(["name", "seg_idx"]).reset_index(drop=True)

# Load all 1,115 segments aligned to df row order
X_list = []
for name, grp in df.groupby("name", sort=False):
    x = np.load(f"{PROC}/sessions/{name}.npy").astype(np.float32)
    x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -50.0, 50.0)
    assert x.shape[0] == len(grp), f"Mismatch in {name}"
    X_list.append(x)
X_all = np.concatenate(X_list, axis=0)                  # (1115, 420, 8)
t_all = (df["elapsed_min"].values.astype(np.float32) / 15.0)
yc_all = df["at_risk"].values.astype(np.float32)
yr_all = df["rating"].values.astype(np.float32)

class Sensor1DCNN(nn.Module):
    def __init__(self, in_ch=8, drop=0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(24), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(24, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(),
        )
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(32 * 2 + 1, 32)
        self.cls_head = nn.Linear(32, 1)
        self.reg_head = nn.Linear(32, 1)

    def forward(self, x, t_min):
        # x: (B, 420, 8) -> (B, 8, 420)
        h = self.net(x.transpose(1, 2))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1), t_min.unsqueeze(-1)], dim=-1)
        z = self.drop(F.relu(self.fc(pooled)))
        logit = self.cls_head(z).squeeze(-1)
        pred_r = 1.0 + 3.0 * torch.sigmoid(self.reg_head(z).squeeze(-1))
        return logit, pred_r

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def train_predict_1dcnn(tr_mask, va_mask, seeds=(42, 43, 44), epochs=30, bs=64):
    mu = X_all[tr_mask].mean(axis=(0, 1), keepdims=True)
    sd = X_all[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6

    X_tr = torch.tensor(np.clip((X_all[tr_mask] - mu) / sd, -5.0, 5.0), dtype=torch.float32, device=device)
    t_tr = torch.tensor(t_all[tr_mask], dtype=torch.float32, device=device)
    yc_tr = torch.tensor(yc_all[tr_mask], dtype=torch.float32, device=device)
    yr_tr = torch.tensor(yr_all[tr_mask], dtype=torch.float32, device=device)

    X_va = torch.tensor(np.clip((X_all[va_mask] - mu) / sd, -5.0, 5.0), dtype=torch.float32, device=device)
    t_va = torch.tensor(t_all[va_mask], dtype=torch.float32, device=device)

    pos_w = float((yc_all[tr_mask] == 0).sum() / max((yc_all[tr_mask] == 1).sum(), 1))
    p_acc = np.zeros(va_mask.sum(), dtype=np.float64)
    r_acc = np.zeros(va_mask.sum(), dtype=np.float64)

    for s in seeds:
        seed_all(s)
        model = Sensor1DCNN(in_ch=8, drop=0.35).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
        huber = nn.SmoothL1Loss()

        n_tr = X_tr.shape[0]
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bs):
                idx = perm[i:i + bs]
                if len(idx) < 2: continue
                opt.zero_grad()
                logit, pr = model(X_tr[idx], t_tr[idx])
                loss = bce(logit, yc_tr[idx]) + 0.5 * huber(pr, yr_tr[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            logit, pr = model(X_va, t_va)
            p_acc += torch.sigmoid(logit).cpu().numpy() / len(seeds)
            r_acc += pr.cpu().numpy() / len(seeds)

    return p_acc, r_acc

def metric_dict(exp, split_name, y_c, p_c, y_r, p_r):
    pred_c = (p_c >= 0.5).astype(int)
    has_both = len(np.unique(y_c)) > 1
    return dict(
        experiment=exp, model="1D-CNN", input="Raw Seq (420x8) + Time", split=str(split_name),
        f1=f1_score(y_c, pred_c, zero_division=0),
        recall=recall_score(y_c, pred_c, zero_division=0),
        pr_auc=average_precision_score(y_c, p_c) if has_both else np.nan,
        roc_auc=roc_auc_score(y_c, p_c) if (has_both and len(np.unique(p_c)) > 1) else 0.5,
        mae=mean_absolute_error(y_r, p_r),
    )

# 1. 5-Fold Participant-Grouped CV
rows = []
oof_p, oof_r = np.zeros(len(df)), np.zeros(len(df))
for f in range(5):
    va = (df["fold"].values == f)
    p, r = train_predict_1dcnn(~va, va)
    oof_p[va], oof_r[va] = p, r
    rows.append(metric_dict("Exp1_Main", f, yc_all[va], p, yr_all[va], r))

m_cv = pd.DataFrame(rows)
print(
    f"Exp1 5-Fold CV  | 1D-CNN | F1 {m_cv['f1'].mean():.3f}+/-{m_cv['f1'].std():.3f} | "
    f"Rec {m_cv['recall'].mean():.3f}+/-{m_cv['recall'].std():.3f} | "
    f"PR-AUC {m_cv['pr_auc'].mean():.3f}+/-{m_cv['pr_auc'].std():.3f} | "
    f"ROC {m_cv['roc_auc'].mean():.3f} | MAE {m_cv['mae'].mean():.3f}"
)

# 2. Pool-Safe Leave-One-Game-Out (RQ3)
rq3_rows = []
for game in sorted(df["game"].unique()):
    te = (df["game"] == game).values
    te_pids = set(df.loc[te, "participant"])
    tr = (~df["participant"].isin(te_pids)).values
    p, r = train_predict_1dcnn(tr, te)
    rq3_rows.append(metric_dict("Exp5_RQ3_Holdout", game, yc_all[te], p, yr_all[te], r))

m_rq3 = pd.DataFrame(rq3_rows)
print(
    f"Exp5 RQ3 Holdout| 1D-CNN | F1 {m_rq3['f1'].mean():.3f}+/-{m_rq3['f1'].std():.3f} | "
    f"Rec {m_rq3['recall'].mean():.3f}+/-{m_rq3['recall'].std():.3f} | "
    f"PR-AUC {m_rq3['pr_auc'].mean():.3f}+/-{m_rq3['pr_auc'].std():.3f} | "
    f"ROC {m_rq3['roc_auc'].mean():.3f} | MAE {m_rq3['mae'].mean():.3f}"
)

# Save cleanly (deduplicated) into results/metrics_all.csv and results/oof_all.parquet
oof_all = pd.read_parquet("results/oof_all.parquet")
oof_all["prob_1dcnn"] = oof_p
oof_all["pred_rating_1dcnn"] = oof_r
oof_all.to_parquet("results/oof_all.parquet", index=False)

met = pd.read_csv("results/metrics_all.csv")
met["split"] = met["split"].astype(str)
new_df = pd.concat([m_cv, m_rq3], ignore_index=True)
met = pd.concat([met, new_df], ignore_index=True).drop_duplicates(
    subset=["experiment", "model", "split"], keep="last"
)
met.to_csv("results/metrics_all.csv", index=False)
print("Updated results/metrics_all.csv and results/oof_all.parquet with 1D-CNN.")
