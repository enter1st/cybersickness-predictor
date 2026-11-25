# VR Sickness Inspector: Detecting Cybersickness-Risk Segments in VR Gameplay with Machine Learning and Deep Learning

**Hanyang University · Fall 2026 · ITE351 AI & Applications · Group 14**

## Members

| Name | Organization | Email | Role |
|---|---|---|---|
| Hyeonmin Choi | Department of Information Systems, Hanyang University | daniel794@hanyang.ac.kr | Data pipeline, feature extraction, ML models, SHAP analysis |
| Togtokhbayar Bilegt | Department of Data Science, Hanyang University | bilegt20051105@gmail.com | Deep learning models, evaluation, visualization, demo video |

## Abstract

Many people feel dizzy or nauseous in virtual reality (VR), and this cybersickness is one of the main barriers to wider VR use. Game studios check comfort by inviting people to play and asking how they feel, which is slow and expensive, and store comfort ratings are often set by hand. We build **VR Sickness Inspector**, an AI tool that takes a VR gameplay recording and reports (1) a sickness-risk score for every one-minute segment, (2) the likely cause of each risky segment, and (3) an overall comfort rating for the game. We use only the public VR.net dataset, which contains real gameplay sessions from 82 VR games with sickness ratings reported by players about once a minute. We compare machine learning models on hand-crafted motion features with deep learning models on raw sensor sequences and screen frames, and we test whether the tool still works on games it has never seen.

## I. Introduction

**Motivation.** Cybersickness causes dizziness, nausea and eye strain, and many players stop a VR session early because of it. Before release, studios usually find sick-making scenes through user testing: they recruit players, record sessions and collect questionnaires. This takes time and money, so small teams often skip it. VR stores also show a comfort label (for example, *Comfortable*, *Moderate*, *Intense*), but it is usually decided by people rather than measured.

**Why sickness happens.** The sensory conflict theory explains cybersickness as a mismatch between what the eyes see and what the body feels. In VR, the virtual camera may move quickly through the world while the player's real head and body stay still. The larger and longer this mismatch, the more likely the player is to feel sick.

**Goal.** We build an inspection tool for VR developers. Given a gameplay log (head tracking, virtual camera, controller input and screen frames), the tool:

1. predicts a **sickness-risk score** for each one-minute segment,
2. explains the **main cause** of each risky segment (for example, fast camera rotation or joystick locomotion) and suggests a common fix,
3. summarizes the session into a **comfort rating** (Comfortable / Moderate / Intense).

**Research questions.**

- **RQ1.** Do machine learning models on hand-crafted features or deep learning models on raw data predict sickness more accurately?
- **RQ2.** Does a *visual–vestibular mismatch* feature (virtual camera motion minus real head motion) improve prediction?
- **RQ3.** Can the tool find risky segments in games that were not used for training?

**Constraint.** We use only the VR.net dataset. We do not use any external dataset or model pretrained on external data (for example, ImageNet weights).

## II. Datasets

### VR.net

VR.net (Wen et al., 2023) is a public dataset of real VR gameplay released under the CC BY-NC-SA license and distributed by its authors through Google Drive. It contains:

- **82** commercial VR games, 7–11 sessions per game
- **412** participants, **798** sessions; each participant played two sessions
- about **14 minutes** per session, logged at about **7 rows per second**
- a self-reported motion sickness rating, `MS_rating`, recorded about **once per minute** (about 13 ratings per session); 794 of 798 sessions have ratings

Each session folder (`<participant>_<session>_<game>`) holds a `data_file.csv` and a `video/` folder of screen captures. `main_log.csv` lists which data types each session has.

| Type | Columns | Use in this project |
|---|---|---|
| Label | `MS_rating` | Sickness rating |
| Head pose | `head_dir`, `head_pos`, `head_vel`, `head_angvel` | Real body motion |
| Virtual camera | `v_matrix`, `p_matrix` | Virtual camera motion |
| Controller | `Thumbstick`, `Buttons`, `IndexTrigger`, `HandTrigger` | Artificial locomotion, input activity |
| Eye gaze | `left_eye`, `right_eye`, `confidence` | Gaze stability (optional) |
| Screen | `video/*.jpg` (480 × 528) | Frame differences, optical flow |

### Subset used

Virtual camera matrices exist in only **318** sessions, so we download 10–15 games (about 15–20 GB) chosen mainly from sessions that have camera, pose, controller, video and rating data.

### First look at the data

We opened all 9 sessions of the game *Army_Men*. Each `data_file.csv` has 33 columns and 5,000–6,200 rows. Ratings ranged from 1 to 4. Of 117 ratings, 83 were 1, 24 were 2, 6 were 3 and 4 were 4, so the labels are **highly imbalanced**. In some sessions the rating rose over time (for example, 1 → 3 → 4 in session `24_1`), which shows that sickness builds up during play.

### Preprocessing

- **Segmentation.** Each rating closes a segment that covers the previous minute; one segment is one sample.
- **Labels.** Binary label *at risk* = 1 if `MS_rating` ≥ 2, otherwise 0. The raw rating is also used as a regression target.
- **Cleaning.** Parse vector strings such as `(x, y, z)` into numbers, drop or interpolate missing values, and normalize each sensor.
- **Exploratory analysis.** Rating distribution, mean rating per game, rating versus elapsed time, and correlation between features and ratings.

## III. Methodology

### 1. Feature extraction (per one-minute segment)

| Group | Features |
|---|---|
| Head | Mean, max and standard deviation of linear and angular head velocity |
| Camera | Translation and rotation speed of the virtual camera, computed from consecutive `v_matrix` values |
| Mismatch | Camera motion minus head motion (translation and rotation) |
| Controller | Share of time with thumbstick locomotion, button press rate |
| Screen | Mean frame difference and mean optical-flow magnitude (OpenCV) |
| Context | Elapsed time, session number (first or second), previous rating |

### 2. Models

- **Baselines.** Always predict *not at risk*; a rule that uses elapsed time only.
- **Machine learning.** Logistic regression, random forest and XGBoost on the feature table.
- **Deep learning 1: sensor model.** A 1D-CNN and a GRU that read the raw one-minute sequence of head, camera and controller signals, trained from scratch.
- **Deep learning 2: screen model.** A small CNN (3–4 convolutional layers) trained from scratch on 64 × 64 grayscale frame-difference images. Optional: self-supervised pretraining on VR.net's own unlabeled frames by predicting head angular velocity between two frames (the answer is already in the log), then fine-tuning for sickness.
- **Fusion.** Concatenate the outputs of the sensor and screen models and train a final classifier.

### 3. Inspection tool

1. Split a new session into one-minute segments and predict a risk score for each.
2. Draw a timeline of risk over the session.
3. Use SHAP values to name the main cause of each risky segment, and map each cause to a common fix (for example, fast rotation → snap turning; joystick locomotion → vignette or teleport).
4. Average segment risks into a comfort rating for the session or game.
5. Provide the tool as a Jupyter notebook and a simple Streamlit page.

### 4. Training setup

- Class imbalance: class weights (focal loss for deep models).
- Overfitting control: small models, dropout and early stopping; overlapping sliding windows add training samples for the deep models.
- Tools: Python, pandas, scikit-learn, XGBoost, PyTorch, OpenCV, SHAP.

## IV. Evaluation & Analysis

### Splits

- **Participant split.** 5-fold GroupKFold by participant, so no person appears in both training and test sets.
- **Game split.** Hold out whole games to test the tool on unseen games (RQ3), which matches the real use case of checking a new game.

### Metrics

- Classification: F1, recall and PR-AUC for the *at risk* class (accuracy is misleading with imbalanced labels).
- Regression: mean absolute error (MAE) of the rating.
- Comfort rating: agreement between the predicted rating and the rating derived from players' actual mean scores.

### Experiments

| # | Experiment | Answers |
|---|---|---|
| 1 | Compare baselines, ML, sensor DL, screen DL and fusion | RQ1 |
| 2 | Train with and without the mismatch features | RQ2 |
| 3 | Remove one feature group at a time (head, camera, controller, screen) | Which signals matter |
| 4 | SHAP importance plots | What drives sickness |
| 5 | Game-level hold-out | RQ3 |
| 6 | Case study: actual rating curve vs predicted risk timeline for one session | Tool usefulness |
| 7 | Vary the risk threshold and plot missed segments vs false alarms | Choosing an operating point |

### Results

*To be added.*

| Model | Input | F1 | Recall | PR-AUC | MAE |
|---|---|---|---|---|---|
| Always *not at risk* | – | | | | |
| Elapsed-time rule | Time | | | | |
| Logistic regression | Features | | | | |
| Random forest | Features | | | | |
| XGBoost | Features | | | | |
| 1D-CNN / GRU | Sensor sequence | | | | |
| Small CNN | Frame differences | | | | |
| Fusion | Sensor + screen | | | | |

## V. Related Work

- **VR.net** (Wen et al., 2023) introduced the dataset we use and showed early sickness-prediction results. We turn the data into a practical inspection tool and study which signals matter most.
- **Sensory conflict theory** (Reason & Brand, 1975) motivates our visual–vestibular mismatch feature.
- **Simulator Sickness Questionnaire** (Kennedy et al., 1993) is the standard way to measure cybersickness after exposure; VR.net instead records ratings during play, which allows minute-level prediction.
- **Machine learning for VR sickness** (Padmanaban et al., 2018) predicted sickness in 360° stereoscopic videos from visual features. We add head tracking, virtual camera and controller signals from interactive games.
- **Tools.** XGBoost (Chen & Guestrin, 2016), GRU (Cho et al., 2014) and SHAP (Lundberg & Lee, 2017).

## VI. Conclusion

*To be completed after the experiments.* This section will report the best model, the most important sickness factors, and how well the tool works on unseen games.

**Limitations.**

- Ratings come about once per minute, so short spikes of sickness may be missed.
- Most ratings are low, so the high-risk class is small.
- Only some sessions include virtual camera data.
- The tool estimates risk for developers; it is not a medical diagnosis tool.

**Future work.** A game-engine plug-in that checks comfort during development, and personalization that accounts for each player's sensitivity.

## References

1. E. Wen et al., "VR.net: A Real-world Dataset for Virtual Reality Motion Sickness Research," arXiv:2306.03381, 2023.
2. J. T. Reason and J. J. Brand, *Motion Sickness*. London: Academic Press, 1975.
3. R. S. Kennedy, N. E. Lane, K. S. Berbaum, and M. G. Lilienthal, "Simulator Sickness Questionnaire: An enhanced method for quantifying simulator sickness," *Int. J. Aviation Psychology*, vol. 3, no. 3, pp. 203–220, 1993.
4. N. Padmanaban, T. Ruban, V. Sitzmann, A. M. Norcia, and G. Wetzstein, "Towards a machine-learning approach for sickness prediction in 360° stereoscopic videos," *IEEE TVCG*, vol. 24, no. 4, pp. 1594–1603, 2018.
5. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. KDD*, 2016.
6. K. Cho et al., "Learning phrase representations using RNN encoder–decoder for statistical machine translation," in *Proc. EMNLP*, 2014.
7. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Proc. NeurIPS*, 2017.

## Schedule

| Dates | Work |
|---|---|
| Nov 26–28 | Download data, build segment table, exploratory analysis (Sections I–II) |
| Nov 29–Dec 1 | Feature extraction, ML models, SHAP (Section III) |
| Dec 2–4 | Sensor and screen deep learning models, fusion, game-level hold-out |
| Dec 5–7 | Results, figures, demo and video (Sections IV–VI) |
| Dec 8 | IEEE two-column formatting and printing for the Dec 9 oral exam |

## Progress Log

- **2026-11-04**: Group registered (G14), blog created, research idea proposed.
- **2026-11-26**: Changed the topic to VR Sickness Inspector using the public VR.net dataset instead of collecting our own ratings. Verified the dataset files and drafted all sections.
