$readme = @'
# VR Sickness Inspector: Detecting Cybersickness-Risk Segments in VR Gameplay with Machine Learning and Deep Learning

**Hanyang University · Fall 2026 · ITE351 AI & Applications · Group 10**

> **Demo & Blog Walkthrough Video (<10 min):** *[Add YouTube link here after recording]*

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
| Togtokhbayar Bilegt | Department of Data Science, Hanyang University | bilegt20051105@gmail.com | Deep learning models, evaluation, visualization, demo video |

---

## Abstract

Cybersickness—dizziness, nausea, and disorientation during virtual reality (VR) play—remains a major barrier to mainstream VR adoption. Studios typically evaluate comfort through slow, expensive user studies, and storefront comfort labels are assigned manually rather than measured from gameplay. We build **VR Sickness Inspector**, a multimodal AI diagnostic tool that takes a VR gameplay log and outputs (1) a per-minute cybersickness-risk score, (2) a TreeSHAP root-cause diagnosis paired with an actionable developer fix for each flagged minute, and (3) a session comfort rating (*Comfortable*, *Moderate*, or *Intense*). Using only the public **VR.net** dataset with zero external pretraining, we evaluate 10 model configurations across **1,115 one-minute segments** from **91 sessions, 73 participants, and 10 commercial VR games** under strict 5-fold participant-grouped cross-validation and pool-safe leave-one-game-out hold-out. Our **Causal Session GRU** achieves the highest overall risk ranking (**0.562 PR-AUC** on 5-fold CV; **0.602 PR-AUC / 0.673 ROC-AUC** on 10 unseen games), our **Small Screen CNN** achieves the highest detection F1 (**0.560 CV / 0.537 unseen games**), and **1D-CNN** achieves the lowest rating error (**0.689 CV / 0.711 unseen games MAE**). Ablation and SHAP analyses reveal that **cumulative rotational visual–vestibular mismatch** (`cum_mm_rot_mean`) and **cumulative thumbstick locomotion dose** (`cum_stick_dose`) are the strongest sickness drivers, while raw physical head velocity acts as a confounder in active standing games such as *Horizon Boxing*.

---

## I. Introduction

**Motivation.** Cybersickness causes dizziness, nausea, and eye strain, often forcing players to quit VR sessions early. Before launch, studios rely on manual user testing—recruiting players, running sessions, and collecting questionnaires—which is slow and costly for smaller teams. Storefront comfort labels (*Comfortable*, *Moderate*, *Intense*) are likewise set by hand rather than measured quantitatively from gameplay telemetry.

**Why sickness happens.** Sensory conflict theory (Reason & Brand, 1975) explains cybersickness as a mismatch between visual motion and vestibular (inner-ear) feedback. In VR, artificial locomotion moves the virtual camera through the world while the player's physical head stays relatively stationary. Because discomfort accumulates across minutes of exposure, sustained mismatch is far more sickening than brief physical head movement.

**Goal.** We build **VR Sickness Inspector**, an offline developer inspection tool. Given a gameplay session (head tracking, virtual camera matrices, controller inputs, and screen captures), the tool:

1. predicts a **cybersickness-risk probability** for every one-minute segment,
2. identifies the **primary physical driver** of each flagged minute via TreeSHAP and maps it to a concrete VR comfort fix (e.g., snap turning, dynamic FOV vignette, teleportation), and
3. aggregates segment risk into an interpretable **comfort tier** (*Comfortable* / *Moderate* / *Intense*).

**Research questions.**

- **RQ1.** Do tabular machine learning models on hand-crafted causal features or deep learning models on raw sensor sequences and screen frames predict cybersickness more accurately?
- **RQ2.** Does explicit *visual–vestibular mismatch* (virtual camera motion minus real head motion) improve prediction over raw kinematics?
- **RQ3.** Can the models generalize to detect risky segments in VR games never seen during training?

**Constraint.** All models are trained strictly from scratch on the public VR.net dataset. No external datasets or pretrained weights (e.g., ImageNet backbones) are used.

---

## II. Datasets

### VR.net Overview

VR.net (Wen et al., 2024) is a real-world VR gameplay dataset distributed under CC BY-NC-SA containing **82** commercial VR games, **412** participants, and **798** sessions (~14 minutes each, logged at ~7 Hz) with a self-reported motion sickness score (`MS_rating`, 1–4) recorded roughly once per minute.

| Modality | Columns / Source | Role in Pipeline |
|---|---|---|
| Label | `MS_rating` (1–4) | Binary `at_risk = 1` if `MS_rating >= 2`; raw rating for regression |
| Head pose | `head_vel`, `head_angvel` | Real physical head motion |
| Virtual camera | `v_matrix` (4×4 view matrix) | Virtual camera translation and rotation speed |
| Controller | `Thumbstick`, `Buttons` | Artificial locomotion intensity and action rate |
| Screen | `video/*.jpg` (480×528) | 64×64 grayscale frame differences & OpenCV Farneback optical flow |

### Curated 10-Game Multimodal Subset

Because virtual camera matrices (`v_matrix`) are present in only 318 of 798 VR.net sessions, we curated **10 diverse games** with complete pose, camera, controller, video, and rating logs. Out of 92 raw sessions, **91 valid sessions** passed validation (`131_2_Kawaii_Daycare` was excluded for missing `v_matrix`), yielding **1,115 one-minute segments** across **73 participants**.

- **Class balance:** **462 at-risk segments (41.4%)** vs. **653 not at risk (58.6%)**.
- **Screen coverage:** **100.0% valid frame-difference pairs** (`16` evenly spaced `64×64` grayscale pairs per segment) across all 91 sessions and 1,115 segments.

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
| **Total** | **91** | **1,115** | **1.663** | **41.4%** | — |

![VR.net 10-Game Cybersickness Risk and Comfort Tiers](figures/fig_game_comfort.png)

### Preprocessing & Data Hygiene

1. **Segmentation:** Each `MS_rating` closes the preceding ~60-second window (minimum 150 rows).
2. **Camera kinematics:** Virtual camera position and orientation are extracted from transposed OpenGL `v_matrix` logs (`R^T` and `-R^T t`), with a teleportation filter rejecting single-frame jumps above physical thresholds.
3. **Missingness handling:** `IndexTrigger` and `HandTrigger` were logged as string tuples and parsed to 100% NaN, so both were dropped cleanly. Remaining startup camera NaNs (1.5% of segments) are imputed with training-fold medians inside each CV split to prevent leakage.

---

## III. Methodology

### 1. Strictly Causal Feature Engineering (Tabular Track)

Early v1 experiments using
