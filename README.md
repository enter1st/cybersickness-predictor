# VR Sickness Inspector: Detecting Cybersickness-Risk Segments in VR Gameplay with Machine Learning and Deep Learning

**Hanyang University · Fall 2026 · ITE351 AI & Applications · Group 10**

> **Demo & Blog Walkthrough Video:** [Watch on YouTube (6:13)](https://youtu.be/cX0ttlPPROg)<br>
> **Final IEEE Blog PDF:** [final_blog/vr_sickness_inspector_ieee.pdf](final_blog/vr_sickness_inspector_ieee.pdf)

## Table of Contents

- [Members](#members)
- [Abstract](#abstract)
- [I. Introduction](#i-introduction)
- [II. Datasets](#ii-datasets)
- [III. Methodology](#iii-methodology)
- [IV. Evaluation & Analysis](#iv-evaluation--analysis)
- [V. Related Work](#v-related-work)
- [VI. Conclusion](#vi-conclusion)
- [References](#references)
- [Repository Structure & Reproducibility](#repository-structure--reproducibility)
- [Progress Log](#progress-log)

---

## Members

| Name | Organization | Email | Role |
|---|---|---|---|
| Hyeonmin Choi | Department of Information Systems, Hanyang University | daniel794@hanyang.ac.kr | Data pipeline, feature extraction, ML models, SHAP analysis |
| Togtokhbayar Bilegt | Department of Data Science, Hanyang University | bilegt20051105@gmail.com | Deep learning model (1D-CNN), evaluation, visualization, demo video |

---

## Abstract

Cybersickness—dizziness, nausea, and disorientation during virtual reality (VR) play—remains a major barrier to mainstream VR adoption. Studios typically evaluate comfort through slow, expensive user studies, and storefront comfort labels are assigned manually rather than measured from gameplay. We build **VR Sickness Inspector**, an AI diagnostic tool that takes a VR gameplay log and outputs (1) a per-minute cybersickness-risk score, (2) a TreeSHAP root-cause diagnosis paired with an actionable developer fix for each flagged minute, and (3) a session comfort rating (*Comfortable*, *Moderate*, or *Intense*). Using only the public **VR.net** dataset with zero external pretraining, we compare three tabular machine learning models (**Logistic Regression**, **Random Forest**, and **XGBoost** with feature-group and OpenCV screen ablations) against a raw-sequence deep learning model (**1D-CNN**) and two baselines across **1,115 one-minute segments** from **91 sessions, 73 participants, and 10 commercial VR games** under strict 5-fold participant-grouped cross-validation and pool-safe leave-one-game-out hold-out. Among the four models compared, **XGBoost (-Head +Screen)** achieves the highest F1 (**0.543 ± 0.037**) and PR-AUC (**0.537**, with **0.629 ROC-AUC**) on 5-fold CV, while **XGBoost (-Head)** leads the three models evaluated on unseen-game risk detection (**0.525 F1**, **0.609 Recall**, **0.538 PR-AUC**), though margins fall within cross-fold spread. Meanwhile, our **1D-CNN** trained directly on raw sensor sequences achieves the highest raw accuracy (**60.2%**) and lowest rating prediction error in both settings (**0.689 CV / 0.711 unseen-game MAE**). TreeSHAP suggests that **sustained thumbstick locomotion (`cum_stick_dose`) and translational vection (`cam_head_ratio`, `cum_mm_trans_dose`)** raise predicted cybersickness risk, whereas high unsigned rotational mismatch (`cum_mm_rot_mean`) shows an inverse association—hypothesized to act as a game-style proxy—and ablation indicates raw physical head velocity acts as a confounder in physically active titles such as *Horizon Boxing*.

---

## I. Introduction

**Motivation.** Cybersickness causes dizziness, nausea, and eye strain, often forcing players to quit VR sessions early. Before launch, studios rely on manual user testing—recruiting players, running sessions, and collecting questionnaires—which is slow and costly for smaller teams. Storefront comfort labels (*Comfortable*, *Moderate*, *Intense*) are likewise set by hand rather than measured quantitatively from gameplay telemetry.

**Why sickness happens.** Sensory conflict theory (Reason & Brand, 1975) explains cybersickness as a mismatch between visual motion and vestibular (inner-ear) feedback. In VR, artificial locomotion moves the virtual camera through the world while the player's physical head stays relatively stationary. Because discomfort accumulates across minutes of exposure, sustained mismatch is far more sickening than brief physical head movement.

**Goal.** We build **VR Sickness Inspector**, an offline developer inspection tool. Given a gameplay session (head tracking, virtual camera matrices, controller inputs, and screen captures), the tool:

1. predicts a **cybersickness-risk probability** for every one-minute segment,
2. identifies the **primary physical driver** of each flagged minute via TreeSHAP and maps it to a concrete VR comfort fix (e.g., snap turning, dynamic FOV vignette, teleportation), and
3. aggregates segment risk into an interpretable **comfort tier** (*Comfortable* / *Moderate* / *Intense*).

**Research questions.**

- **RQ1.** Do tabular machine learning models (Logistic Regression, Random Forest, XGBoost) on hand-crafted causal features or a deep learning model (1D-CNN) on raw sensor sequences predict cybersickness more accurately?
- **RQ2.** Does explicit *visual–vestibular mismatch* (virtual camera motion minus real head motion) improve prediction over raw kinematics?
- **RQ3.** Can the models generalize to detect risky segments in VR games never seen during training?

**Constraint.** All models are trained strictly from scratch on the public VR.net dataset. No external datasets or pretrained weights are used.

---

## II. Datasets

### VR.net Overview

VR.net (Wen et al., 2024) is a real-world VR gameplay dataset distributed under CC BY-NC-SA. While the published abstract describes 100 games and 500 participants overall, the **publicly released subset** contains **82** commercial VR games and **798** sessions (~14 minutes each, logged at ~7 Hz, spanning 412 participant IDs in the released logs) with a self-reported motion sickness score (`MS_rating`, verified **1–5** in our 91-session subset) recorded roughly once per minute.

| Modality | Columns / Source | Role in Pipeline |
|---|---|---|
| Label | `MS_rating` (1–5) | Binary `at_risk = 1` if `MS_rating >= 2`; raw rating for regression |
| Head pose | `head_vel`, `head_angvel` | Real physical head motion |
| Virtual camera | `v_matrix` (4×4 view matrix) | Virtual camera translation and rotation speed |
| Controller | `Thumbstick`, `Buttons` | Artificial locomotion intensity and action rate |
| Screen | `video/*.jpg` (480×528) | OpenCV grayscale frame differences & Farneback optical flow |

### Curated 10-Game Subset

Because virtual camera matrices (`v_matrix`) are present in only 318 of 798 VR.net sessions, we curated **10 diverse games** with complete pose, camera, controller, video, and rating logs. Out of 92 raw sessions, **91 valid sessions** passed validation (`131_2_Kawaii_Daycare` was excluded for missing `v_matrix`), yielding **1,115 one-minute segments** across **73 participants**.

- **Class balance:** **462 at-risk segments (41.4%)** vs. **653 not at risk (58.6%)**.
- **Screen coverage:** **100.0% valid frame pairs** across all 91 sessions and 1,115 segments for OpenCV motion-feature extraction.

| Game | Valid Sessions | Segments | Mean `MS_rating` | At-Risk Share (`>= 2`) | Empirical Tier |
|---|---:|---:|---:|---:|---|
| `Horizon_Boxing` | 10 | 122 | 1.221 | 16.4% | Comfortable |
| `Army_Men` | 9 | 116 | 1.414 | 29.3% | Comfortable |
| `Kawaii_Daycare` | 9 | 108 | 1.537 | 33.3% | Moderate |
| `Mars_Miners` | 7 | 85 | 1.471 | 35.3% | Moderate |
| `Pirate_Life` | 11 | 140 | 1.736 | 37.1% | Moderate |
| `Barnyard` | 10 | 122 | 1.713 | 41.0% | Moderate |
| `Zombie` | 10 | 118 | 1.678 | 43.2% | Moderate |
| `Creature_Feature` | 8 | 101 | 1.762 | 56.4% | Intense |
| `Wild_Quest` | 7 | 85 | 2.247 | 64.7% | Intense |
| `City_Parkour` | 10 | 118 | 2.093 | 65.3% | Intense |
| **Total** | **91** | **1,115** | **1.677** | **41.4%** | — |

*Empirical Tier Rule (Section II):* Games are grouped by observed at-risk segment share (`Comfortable < 30%`, `Moderate 30–50%`, `Intense > 50%`). This empirical dataset share is distinct from the Inspector's predicted-probability thresholds in Section III.3.

![VR.net 10-Game Cybersickness Risk and Comfort Tiers](figures/fig_game_comfort.png)

### Preprocessing & Data Hygiene

1. **Segmentation:** Each `MS_rating` closes the preceding ~60-second window (minimum 150 rows).
2. **Camera kinematics:** Virtual camera position and orientation are extracted from transposed OpenGL `v_matrix` logs (`R^T` and `-R^T t`), with a teleportation filter rejecting single-frame jumps above physical thresholds.
3. **Missingness handling:** `IndexTrigger` and `HandTrigger` were logged as string tuples and parsed to 100% NaN, so both were dropped cleanly. Remaining startup camera NaNs (1.5% of segments) are imputed with training-fold medians inside each CV split to prevent leakage.

---

## III. Methodology

### 1. Strictly Causal Feature Engineering (Tabular Track)

Early v1 experiments using isolated single-minute features lost to a simple `Elapsed-time` baseline (XGBoost ROC-AUC 0.584 vs. 0.631) because cybersickness is cumulative and raw head speed conflates physical exercise (*Horizon Boxing*) with artificial locomotion. In v2, we engineered **strictly causal** cumulative features (expanding mean and cumulative exposure dose from minute `1..t` within each session, using zero future frames or past ratings) and signed vection features:

| Group | Features |
|---|---|
| **Head** (7) | `head_speed_{mean,std,p95}`, `head_ang_{mean,std,p95}`, `cum_head_speed_mean` |
| **Camera** (9) | `cam_trans_{mean,std,p95}`, `cam_rot_{mean,std,p95}`, `cum_cam_{trans,rot}_mean`, `cum_cam_rot_dose` |
| **Mismatch** (14) | `mm_trans_{mean,std,p95}`, `mm_rot_{mean,std,p95}`, signed `vection_{trans,rot}`, `cam_head_ratio`, expanding means & cumulative doses |
| **Controller** (7) | `stick_{mean,std,p95}`, `stick_active`, `btn_rate`, `cum_stick_active`, `cum_stick_dose` |
| **Context** (2) | `elapsed_min`, `session` (first vs. second session) |
| **Screen (OpenCV)** (9) | `frame_diff_{mean,std,p95}`, `optflow_{mean,std,p95}`, `cum_frame_diff_mean`, `cum_optflow_{mean,dose}` |

### 2. Model Architectures (4 Core Models + 2 Baselines)

- **Baselines:** *Always not at risk* (class-prior floor) and *Elapsed-time rule* (`LogisticRegression` + `Ridge` using `elapsed_min` only).
- **Logistic Regression:** L2-regularized linear classifier (paired with `Ridge` regression for `MS_rating`) with fold-internal median imputation and standardization on all 39 causal sensor features.
- **Random Forest:** 400 shallow decision trees (`max_depth=4`, class-balanced) capturing non-linear interactions without overfitting on 91 sessions.
- **XGBoost:** Heavily regularized gradient-boosted trees (120 trees, `max_depth=2`, `min_child_weight=12`, L1/L2 penalties) evaluated on all 39 sensor features (`Full`), 32 features dropping raw physical head speed (`-Head`), and 41 multimodal features adding OpenCV screen motion (`-Head +Screen`).
- **1D-CNN (Deep Learning):** 3-layer temporal convolutional network (`Conv1d + BatchNorm + ReLU + MaxPool`) with mean+max temporal pooling over raw `(420 × 8)` one-minute sensor sequences concatenated with normalized `elapsed_min`, trained from scratch with multi-task loss (`BCEWithLogitsLoss` with positive class weight + `0.5 × SmoothL1Loss`) and 3-seed ensembling.

*Scope note:* Three additional exploratory deep models (a causal session GRU, a 2D frame-difference CNN, and a sensor+screen fusion network) were also trained during development (`src/04_gru_and_holdout.py`, `src/04c_screen_cnn_and_fusion.py`), but excluded from the final report to keep a focused, interpretable four-model comparison; their full fold and unseen-game metrics are archived in `results/extra_models.csv`.

### 3. VR Sickness Inspector Tool

Implemented in `notebooks/05_inspector_demo.ipynb`, the inspector uses out-of-fold risk probabilities from our regularized **XGBoost (-Head)** model to plot a minute-by-minute risk timeline against actual `MS_rating`, flags segments above a configurable threshold, extracts the top positive **TreeSHAP** contributor per flagged minute, maps that feature to a concrete developer fix, and assigns the session comfort tier from mean predicted probability (*Comfortable* `< 0.35`, *Moderate* `0.35–0.55`, *Intense* `>= 0.55`). Because class-balanced `scale_pos_weight` centers predicted probabilities closer to 0.50, these probability cutoffs differ from the empirical dataset share rule (`< 30% / 30–50% / > 50%`) in Section II.

---

## IV. Evaluation & Analysis

### Validation Protocol (Leak-Free)

- **5-Fold Participant-Grouped CV (Exp 1–4, 6–7):** Deterministic `StratifiedGroupKFold(n_splits=5)` grouped by `participant`. Every fold maintains 40.1%–42.8% positive rate with **zero participant overlap** across train and validation.
- **Pool-Safe Leave-One-Game-Out Hold-Out (Exp 5 / RQ3):** Every game is held out as an unseen test set across all 10 games. Because VR.net pairs participants across two games (`City_Parkour` ↔ `Creature_Feature` and `Horizon_Boxing` ↔ `Zombie`), any training session belonging to a test-game participant is strictly excluded from training.

### Exp 1: Main Model Comparison (5-Fold Participant-Grouped CV)

| Model | Input | Acc | F1 | Recall | PR-AUC | ROC-AUC | MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| Always not at risk | None | 58.6% | 0.000 ± 0.000 | 0.000 | 0.414 ± 0.010 | 0.500 | 0.795 |
| Elapsed-time rule | Time only | 58.9% | 0.531 ± 0.029 | 0.564 | 0.501 ± 0.020 | **0.631** | 0.746 |
| Logistic Regression | 39 Sensor Feats | 57.2% | 0.536 ± 0.041 | **0.601** | 0.509 ± 0.033 | 0.610 | 0.745 |
| Random Forest | 39 Sensor Feats | 58.2% | 0.528 ± 0.096 | 0.573 | 0.514 ± 0.091 | 0.619 | 0.749 |
| XGBoost (Full) | 39 Sensor Feats | 56.1% | 0.505 ± 0.087 | 0.552 | 0.501 ± 0.083 | 0.602 | 0.757 |
| XGBoost (-Head) | 32 Sensor Feats | 58.0% | 0.538 ± 0.050 | 0.593 | 0.527 ± 0.053 | 0.624 | 0.748 |
| **XGBoost (-Head +Screen)** | **41 Sensor + OpenCV** | 58.7% | **0.543 ± 0.037** | 0.592 | **0.537 ± 0.053** | 0.629 | 0.743 |
| **1D-CNN** | **Raw Seq (420×8) + Time** | **60.2%** | 0.487 ± 0.088 | 0.467 | 0.521 ± 0.065 | 0.617 | **0.689** |

*Note:* Every model sits within ~2.5 percentage points of the 58.6% majority-class floor, which is why we evaluate primarily with F1, Recall, PR-AUC, and MAE. At the default 0.50 threshold, raw accuracy favors conservative predictions (`1D-CNN` leads at 60.2% Acc with 0.467 Recall), whereas class-balanced tabular models trade a point of accuracy to catch ~59–60% of risky minutes (`XGBoost -Head +Screen` leads at 0.543 F1 and 0.537 PR-AUC).

### Exp 2 & 3: Mismatch & Feature-Group Ablations

| XGBoost Configuration | F1 | PR-AUC | ROC-AUC | MAE | Delta PR-AUC vs. Full |
|---|---:|---:|---:|---:|---:|
| XGBoost (Full 39 Feats) | 0.505 ± 0.087 | 0.501 ± 0.083 | 0.602 | 0.757 | — |
| Drop Camera (`-Camera`) | 0.513 ± 0.092 | 0.486 ± 0.069 | 0.601 | 0.757 | -0.015 |
| Drop Context (`-Context`) | 0.513 ± 0.084 | 0.493 ± 0.074 | 0.601 | 0.758 | -0.008 |
| Drop Mismatch (`-Mismatch`) | 0.518 ± 0.098 | 0.495 ± 0.078 | 0.607 | 0.756 | -0.006 |
| Drop Controller (`-Controller`) | 0.495 ± 0.098 | 0.504 ± 0.086 | 0.601 | 0.758 | +0.003 |
| **Drop Raw Head (`-Head`)** | 0.538 ± 0.050 | 0.527 ± 0.053 | 0.624 | 0.748 | **+0.026** |
| **Drop Head + Add Screen (`-Head +Screen`)** | **0.543 ± 0.037** | **0.537 ± 0.053** | **0.629** | **0.743** | **+0.036** |

![Feature Group and Multimodal Ablation](figures/fig_ablation.png)

### Exp 4: What Drives Cybersickness? (Out-of-Fold TreeSHAP)

Out-of-fold TreeSHAP on `XGBoost (-Head)` reveals two complementary patterns that surpass raw elapsed time (`elapsed_min`, mean |SHAP| 0.0729). First, **cumulative thumbstick locomotion dose (`cum_stick_dose`, 0.1317)**, **virtual-to-real motion ratio (`cam_head_ratio`)**, and **cumulative translational mismatch (`cum_mm_trans_dose`)** monotonically push predicted risk upward—reflecting sustained translational vection (e.g., `City_Parkour` averages `cam_head_ratio = 70.9` with 65.3% risk vs. `15.9` in `Horizon_Boxing`). Second, **unsigned cumulative rotational mismatch (`cum_mm_rot_mean`, 0.1380)** ranks #1 overall with an *inverse* association: lower-risk titles (`Horizon_Boxing` 0.251, `Kawaii_Daycare` 0.247) show larger unsigned rotational differences than intense locomotion titles (`Creature_Feature` 0.170, `City_Parkour` 0.184). Because naive sensory-conflict theory would expect the opposite sign, this feature likely acts as a **game-style proxy** (hypothesized to separate physically active or discrete-turn play from sustained smooth locomotion). Likewise, raw physical head velocity confounds physical activity with artificial motion, explaining why dropping raw `Head` while retaining `Mismatch` raised XGBoost PR-AUC from `0.501` to `0.527` and reduced cross-fold standard deviation by roughly 36–43% (`±0.087` → `±0.050` F1; `±0.083` → `±0.053` PR-AUC).

![XGBoost Out-of-Fold SHAP Feature Importance](figures/fig_shap_summary.png)

### Exp 5 (RQ3): Pool-Safe Leave-One-Game-Out Generalization (10 Unseen Games)

| Model | F1 | Recall | PR-AUC | ROC-AUC | MAE |
|---|---:|---:|---:|---:|---:|
| Elapsed-time rule | 0.516 ± 0.142 | 0.559 | 0.519 ± 0.203 | **0.647** | 0.755 |
| **XGBoost (-Head)** | **0.525 ± 0.168** | **0.609** | **0.538 ± 0.197** | 0.644 | 0.751 |
| **1D-CNN** | 0.406 ± 0.151 | 0.407 | 0.527 ± 0.189 | 0.625 | **0.711** |

![RQ3 Pool-Safe Unseen-Game Hold-Out Performance](figures/fig_rq3_game_holdout.png)

### Exp 6 & 7: Inspector Case Study & Operating-Point Trade-Off

In our case study (`126_2_Kawaii_Daycare`), predicted risk from `XGBoost (-Head)` escalates steadily alongside the player's self-reported `MS_rating` (`1 → 2 → 3 → 4`, peaking at minute 11 where predicted risk reaches its session high of 0.67). Sweeping the probability threshold (Exp 7) lets developers balance missed risky segments against false alarms—choosing lower thresholds for high-recall QA screening or higher thresholds (`~0.55+`) for low-false-alarm comfort auditing.

![Session Risk Timeline Case Study](figures/fig_case_study_timeline.png)

![Operating-Point Threshold Trade-Off](figures/fig_threshold_tradeoff.png)

### Direct Answers to Research Questions

- **RQ1 (ML vs. DL):** Among the four models compared, tabular ML on causal features and raw-sequence DL show complementary strengths, with differences falling within cross-fold spread. **XGBoost (-Head +Screen)** leads F1 and PR-AUC (**0.543 ± 0.037 F1**, **0.537 PR-AUC**), ahead of Logistic Regression (`0.509` PR-AUC), Random Forest (`0.514`), and the `Elapsed-time` baseline (`0.501`) while providing exact TreeSHAP explanations. Meanwhile, **1D-CNN** on raw 7 Hz sensor sequences achieves the **highest raw accuracy (60.2%)** and **lowest rating regression error (0.689 CV / 0.711 unseen-game MAE)** and beats `Elapsed-time` on PR-AUC (`0.521` / `0.527`), though scoring each 1-minute window independently limits its binary F1 (`0.487` CV / `0.406` RQ3) compared to XGBoost's cumulative session features.
- **RQ2 (Visual–Vestibular Mismatch):** Mixed, and within cross-fold noise on the full 39-feature ablation: dropping `Mismatch` alone lowers PR-AUC by `-0.006` (far smaller than the `±0.08` fold spread) while raising F1 (`0.518` vs. `0.505`) and ROC-AUC (`0.607` vs. `0.602`), and dropping `Camera` lowers PR-AUC by `-0.015`. Dropping raw physical head velocity (`-Head`) helped (`+0.026` PR-AUC and ~36–43% lower cross-fold SD), consistent with raw head speed acting as a confounder. In TreeSHAP, mismatch features (`cum_mm_rot_mean`, `cam_head_ratio`, `cum_mm_trans_dose`) rank among the top contributors alongside cumulative thumbstick dose (`cum_stick_dose`), with translational vection pushing risk up while unsigned rotational mismatch likely acts as a game-style proxy.
- **RQ3 (Unseen Games):** Partially yes—among the three models evaluated on 10 strictly unseen games, **XGBoost (-Head)** edges out `Elapsed-time` in **F1 (0.525 vs. 0.516)**, **Recall (0.609 vs. 0.559)**, and **PR-AUC (0.538 vs. 0.519)** (within across-game variance), while **1D-CNN** achieves the lowest unseen-game **MAE (0.711 vs. 0.755)**. However, absolute cross-game risk calibration remains challenging because unlogged game-design factors (comfort vignettes, frame rate, standing vs. seated play) shift baseline sickness across titles.

---

## V. Related Work

- **VR.net** (Wen et al., 2024) introduced the 82-game real-world VR motion sickness dataset and baseline benchmarks. We extend it into an interpretable developer inspection workflow with causal cumulative features, pool-safe unseen-game evaluation, and SHAP-to-fix mapping.
- **Sensory conflict theory** (Reason & Brand, 1975) directly motivates our signed vection and visual–vestibular mismatch features.
- **Simulator Sickness Questionnaire (SSQ)** (Kennedy et al., 1993) measures post-session sickness; VR.net's minute-level `MS_rating` enables localized segment-by-segment risk diagnosis during gameplay.
- **ML for VR sickness** (Padmanaban et al., 2018) predicted discomfort in 360° stereoscopic videos from visual features; our pipeline jointly evaluates head tracking, virtual camera trajectories, controller locomotion, and OpenCV screen motion in interactive commercial VR games.
- **Core algorithms:** XGBoost (Chen & Guestrin, 2016) and TreeSHAP (Lundberg & Lee, 2017).

---

## VI. Conclusion

**VR Sickness Inspector** demonstrates that minute-level cybersickness risk can be predicted and explained strictly from public VR.net gameplay logs without external pretraining. Among the four models compared, **XGBoost (-Head +Screen)** achieves the highest F1 and PR-AUC (**0.543 ± 0.037 F1**, **0.537 PR-AUC**) alongside actionable per-minute TreeSHAP developer fixes, while our raw-sequence **1D-CNN** achieves the highest raw accuracy (**60.2%**) and lowest continuous rating error (**0.689 CV / 0.711 unseen-game MAE**).

**Limitations.**
- Individual player sensitivity varies widely, placing a natural ceiling on participant-independent single-minute prediction (illustrated by Demo 3 in `05_inspector_demo.ipynb`).
- `MS_rating` is collected once per minute, so brief sub-minute spikes are aggregated.
- Cross-game absolute comfort calibration is harder than within-game minute ranking because visual comfort aids (FOV tunneling, vignette strength, refresh rate) are not explicitly logged in VR.net.
- This tool is a developer QA diagnostic, not a clinical or medical instrument.

**Future work.** Integrating the inspector as a Unity/Unreal Engine editor plug-in for real-time playtest profiling, modeling multi-minute sequences end-to-end with recurrent/attention encoders on larger datasets, and adding lightweight per-user calibration from the first 2–3 minutes of play.

---

## References

1. E. Wen, C. Gupta, P. Sasikumar, M. Billinghurst, J. Wilmott, E. Skow, A. Dey, and S. Nanayakkara, "VR.net: A Real-world Dataset for Virtual Reality Motion Sickness Research," *IEEE Trans. Vis. Comput. Graph.*, vol. 30, no. 5, pp. 2330–2336, 2024. doi: 10.1109/TVCG.2024.3372044.
2. J. T. Reason and J. J. Brand, *Motion Sickness*. London: Academic Press, 1975.
3. R. S. Kennedy, N. E. Lane, K. S. Berbaum, and M. G. Lilienthal, "Simulator Sickness Questionnaire: An enhanced method for quantifying simulator sickness," *Int. J. Aviation Psychology*, vol. 3, no. 3, pp. 203–220, 1993.
4. N. Padmanaban, T. Ruban, V. Sitzmann, A. M. Norcia, and G. Wetzstein, "Towards a machine-learning approach for sickness prediction in 360° stereoscopic videos," *IEEE Trans. Vis. Comput. Graph.*, vol. 24, no. 4, pp. 1594–1603, 2018.
5. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. ACM SIGKDD*, 2016, pp. 785–794.
6. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Proc. NeurIPS*, 2017.

---

## Repository Structure & Reproducibility

```text
cybersickness-predictor/
├── requirements.txt                   # Core Python dependencies
├── figures/                           # All 6 evaluation & SHAP plots
├── final_blog/
│   └── vr_sickness_inspector_ieee.pdf # Final 6-page IEEE double-column report
├── notebooks/
│   └── 05_inspector_demo.ipynb        # Interactive VR Sickness Inspector demo
├── results/
│   ├── metrics_all.csv                # Core 4-model fold & unseen-game metrics
│   └── extra_models.csv               # Archived exploratory deep-model metrics
└── src/
    ├── make_splits.py                 # 5-fold StratifiedGroupKFold + RQ3 pool audit
    ├── 03_ml_models_and_cv.py         # Tabular ML v1 baseline & initial SHAP
    ├── 03b_ml_tuned.py                # Causal cumulative + vection ML & ablations
    ├── 04_gru_and_holdout.py          # XGBoost (-Head) SHAP, RQ3 & exploratory GRU
    ├── 04b_1d_cnn.py                  # Sensor 1D-CNN (5-fold CV + RQ3 hold-out)
    ├── 04c_screen_cnn_and_fusion.py   # XGBoost (-Head +Screen) & exploratory CNN/fusion
    ├── 05_make_figures_and_demo.py    # Initial paper figures & demo notebook
    ├── 05c_polish_figures_and_diag.py # Per-game SHAP diagnostics & figure polish
    ├── 05d_simplify_4models.py        # Final 4-model figures & Inspector demo
    └── 05e_compute_cv_accuracy.py     # Reproduces 5-fold CV accuracy table
```

> **Data Note:** Raw VR.net gameplay logs and video frames are not uploaded due to GitHub file-size limits; place the public VR.net dataset locally under `local_data/` (excluded via `.gitignore`) to re-run feature extraction.

---

## Progress Log

- **2026-11-04**: Group registered (G10), blog created, research idea proposed.
- **2026-11-26**: Pivoted to **VR Sickness Inspector** on VR.net; verified dataset schema and drafted initial sections.
- **2026-12-03**: Extracted 10-game sensor & OpenCV screen features (91 sessions, 1,115 segments); locked leak-free 5-fold participant splits and pool-safe RQ3 game splits.
- **2026-12-04**: Completed Logistic Regression, Random Forest, XGBoost (Full/`-Head`/`-Head +Screen`), and 1D-CNN experiments, TreeSHAP analysis, and `05_inspector_demo.ipynb`.
- **2026-12-07**: Finalized focused 4-model comparison, figures, and GitHub blog documentation.
- **2026-12-09**: Uploaded 6:13 YouTube walkthrough video and added final 6-page IEEE double-column PDF (`final_blog/vr_sickness_inspector_ieee.pdf`).