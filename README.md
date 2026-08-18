<div align="center">

# Detection_accidents

### Video Accident Detection with Deep Learning — From Single-Frame CNNs to ConvNeXt + BiLSTM + Attention

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ConvNeXt%20%7C%20BiLSTM%20%7C%20Transformer-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-video%20decoding-5C3EE8?logo=opencv&logoColor=white">
  <img alt="Status" src="https://img.shields.io/badge/status-academic%20research-orange">
  <img alt="License" src="https://img.shields.io/badge/license-unspecified-lightgrey">
</p>

<p><i>Deep learning for spatio-temporal video analysis — binary accident classification</i></p>

**Author:** Cyprien Vial
**Report date:** January 16, 2026

[Overview](#-overview) • [Problem](#-problem-statement) • [Approach](#-model-progression) • [Final Model](#-final-model-convnext-tiny--bilstm--attention) • [Results](#-results) • [Usage](#-installation--usage) • [Structure](#-repository-structure)

</div>

---

## 📌 Overview

This project builds a **binary video classifier** that decides whether a short video clip contains a road **accident** (`pos`) or not (`neg`). The problem is inherently **spatio-temporal**: discriminative evidence can come from a single striking frame (a visible collision) or from a dynamic pattern spread across several frames (a trajectory, sudden braking, an abrupt lateral movement).

The project was run as a genuine **iterative research process** rather than a single fixed pipeline — starting from a deliberately simple single-frame image baseline, then progressively introducing temporal modeling, comparing three model families (**CNN alone → CNN+RNN → CNN+Transformer**), and finally stabilizing training on a meaningfully **imbalanced dataset** (≈65% negative / 35% positive). All design decisions below — and the reasoning behind them — are documented in the accompanying report, **[`Detection_accidents_Rapport.pdf`](./Detection_accidents_Rapport.pdf)**.

---

## 🎯 Problem Statement

- **Task**: binary video classification, `pos` (accident) vs. `neg` (no accident).
- **Class imbalance**: on the final dataset used by `CNN_RNN.py`, **829 negative vs. 455 positive** videos (≈64.6% / 35.4%) — accuracy alone is not a reliable metric here, so precision/recall/F1 on the positive class and a weighted loss are used throughout.
- **Core difficulty**: some accidents are visible on a single frame, others only emerge from motion (acceleration, lateral drift, impact dynamics) — motivating the move from image-level to sequence-level models.

---

## 🧪 Model Progression

The project deliberately explores multiple architecture families before converging on a final model, keeping every intermediate step in the repository for traceability.

| Stage | Script(s) | Idea | Outcome |
|---|---|---|---|
| **1 — Single-frame baseline** | `reste/ResNet18.py` | Fine-tune a pretrained **ResNet18** (later ResNet50) on the **center frame** of each video only | Fast, simple reference point — but blind to motion; an accident before/after the sampled frame is invisible to the model |
| **2 — CNN + LSTM prototype** | `Code/Resnet_Rnn.py` | Formalize a `ResNetLSTMClassifier`: shared CNN encoder per frame → sequence of features → LSTM, with `pack_padded_sequence` support for variable-length videos | Design step towards the final architecture (its `main()` still runs a plain single-image training loop at this stage) |
| **3 — CNN + Transformer hypothesis** | `reste/Resnet50_tranformer.py`, `reste/Opti.py` | Test whether a Transformer encoder attending over a **uniformly-sampled 16-frame clip** would outperform an LSTM: ResNet18 backbone, `[CLS]` token, sinusoidal positional encoding, `AdamW` + `OneCycleLR`, staged **freeze/unfreeze** of the backbone, F1-optimal threshold search | **No significant improvement** over the LSTM — see [why](#why-the-transformer-didnt-win) below |
| **4 — Final model** | `Code/CNN_RNN.py` | **ConvNeXt Tiny** encoder + **bidirectional LSTM** + **attention pooling**, stride-based sampling with a warm-up skip, class-weighted loss, and several training-stability mechanisms | **Val accuracy 0.9844, F1 0.9730** — see [Results](#-results) |

### Why the Transformer didn't win

Despite being a reasonable hypothesis (short sequences → affordable quadratic attention cost, global attention → non-local interactions), the Transformer variants did not beat the LSTM, most plausibly because:

1. the dataset is **moderately sized** for training an attention module, which can overfit more easily than an LSTM when data diversity is limited;
2. the sequence length used (often **16 frames**) may be too short for attention's advantage over a well-tuned bidirectional LSTM to materialize, especially when the discriminative signal is **locally concentrated** (a brief, sudden event);
3. **uniform sampling** can miss the key instant entirely if the accident is very short — a limitation neither architecture can compensate for, which motivated the denser **stride-based sampling** used in the final model.

---

## 🎞️ Video Preprocessing

Every video is converted to a sequence of RGB frame tensors before being fed to a model. Preprocessing strategy varies by stage:

| Aspect | Transformer variants (`reste/`) | Final model (`Code/CNN_RNN.py`) |
|---|---|---|
| **Sampling** | Uniform, fixed 16 frames (`np.linspace`) across the whole video — fixed-length sequences, easy to batch, cheap self-attention | **Stride-based** (`FRAME_STRIDE = 10`), up to `MAX_FRAMES_PER_VIDEO = 100`, with the first **20%** of frames skipped (low-action "stable driving" phase discarded to reduce redundancy and concentrate on informative content); stride auto-adjusts for very short videos |
| **Augmentation** | `VideoSafeTransform` — identical random crop/flip/color-jitter applied to **every frame of a clip**, so augmentation doesn't introduce artificial, incoherent motion | Horizontal flip, color jitter, slight rotation (±10°) — moderate on purpose, to avoid corrupting geometric cues (trajectories, vehicle alignment) |
| **Normalization** | ImageNet mean/std (all variants), 224×224 input |
| **Variable length handling** | Batches are padded to `(B, T_max, C, H, W)` with an explicit `lengths` vector; sequential models use `pack_padded_sequence` so the LSTM never learns spurious correlations from zero-padded frames |

---

## 🏗️ Final Model: ConvNeXt Tiny + BiLSTM + Attention

```text
Video clip
    │  stride sampling (every 10th frame, first 20% skipped, ≤100 frames)
    ▼
ConvNeXt Tiny (ImageNet-pretrained, features only)
    │  AdaptiveAvgPool2d(1) → 768-d vector per frame
    ▼
Bidirectional LSTM (hidden=512, layers=2, dropout=0.3)
    │  pack_padded_sequence — ignores padding
    ▼
Attention pooling (linear score per timestep → softmax → weighted sum)
    │
    ▼
Linear head → accident probability
```

- **Backbone**: `ConvNeXt Tiny`, chosen for its strong modern spatial representations while remaining easy to fine-tune; only the `features` submodule + global average pooling is used, producing a 768-d vector per frame. The full model totals **≈39.6M parameters**.
- **Bidirectional LSTM**: exploits both past and future context in the sampled sequence — useful when an accident is best characterized by a before/after transition. Hidden size 512 / 2 layers / dropout 0.3 balances capacity against overfitting risk and memory (particularly relevant on MPS).
- **Attention pooling**: instead of relying only on the LSTM's final hidden state, a learned attention distribution over valid timesteps lets the model focus on the frames that matter — important since an accident can be concentrated on very few frames, which a plain average would dilute.

### Training configuration

| Hyperparameter | Value | Rationale |
|---|---|---|
| Batch size | 8 | Memory-bound: `(B, T, 3, 224, 224)` tensors through ConvNeXt + LSTM are costly, especially on MPS |
| Learning rate | `1e-4` | Conservative rate for full fine-tuning of a pretrained backbone |
| Optimizer | `AdamW`, weight decay `1e-5` | Light regularization against weight drift |
| Gradient clipping | `max_norm = 1.0` | Prevents gradient explosions common with RNNs |
| LR scheduler | `ReduceLROnPlateau` (factor 0.5, patience 3) | Refines convergence once validation loss plateaus |
| Early stopping | patience 4 | Simple, effective guard against overfitting |
| Max epochs | 50 | — |

### Handling class imbalance

- **Stratified train/val split** (85% / 15%) — preserves class proportions so validation metrics are representative and not accidentally favorable/unfavorable to the positive class.
- **`BCEWithLogitsLoss` with `pos_weight`** — computed as the inverse-frequency class-weight ratio (`w_pos / w_neg`), penalizing missed positives more than false positives, consistent with the domain priority that missing an accident is costlier than a false alarm.

---

## 📊 Results

On the final training run (MPS device), the loaded dataset contains **1,284 videos** (829 `neg`, 455 `pos`); the stratified split yields **1,092 train / 192 validation** videos at the same class proportions. Training is capped at 50 epochs; **early stopping triggers at epoch 16**, with the **best checkpoint at epoch 12**:

| Metric | Value |
|---|:---:|
| Validation accuracy | **0.9844** |
| Validation F1-score | **0.9730** |
| True Positives | 54 |
| False Positives | **0** |
| False Negatives | 3 |
| True Negatives | 135 |

With **zero false positives** and only **3 missed accidents out of 57 positives** in validation, these numbers support both the temporal modeling choice (BiLSTM + attention) and the class-weighting strategy. Predictions are exported to `test_predictions.csv`, then converted to a Kaggle-style `submission.csv` (`video_id`, `label ∈ {0,1}`) by `Code/transfo.py`.

> ⚠️ These are **validation-set** metrics from a single stratified split, not held-out test-set metrics with ground truth — see [Limitations](#-limitations--future-work).

---

## 🗃️ Repository Structure

```text
Detection_accidents/
├── Code/                             # Final, current pipeline
│   ├── CNN_RNN.py                    # Final model: ConvNeXt-Tiny + BiLSTM + attention (train)
│   ├── inference_CNN_RNN.py          # Inference for the final model → test_predictions.csv
│   ├── threshold.py                  # F1-optimal decision-threshold search on validation
│   ├── transfo.py                    # test_predictions.csv → submission.csv (video_id, label)
│   └── Resnet_Rnn.py                 # CNN+LSTM architecture prototype (design step)
├── reste/                            # Earlier iterations, kept for traceability
│   ├── ResNet18.py                   # Stage 1 — single center-frame baseline
│   ├── Resnet50_tranformer.py        # Stage 3 — CNN + Transformer Encoder (full version)
│   ├── Opti.py                       # Stage 3 — CPU-optimized CNN + Transformer variant
│   ├── inference_Resnet.py           # Inference for the ResNet baseline
│   ├── inference_tranfo.py           # Inference for the Transformer variant
│   └── inference_opti.py             # Inference for the CPU-optimized variant
├── Detection_accidents_Rapport.pdf   # Full written report (French) — methodology & rationale
└── README.md
```

> `reste` ("leftover/remainder" in French) holds every architecture explored **before** the final model — kept intentionally rather than deleted, since the report explicitly documents what was tried and why it was or wasn't retained.

---

## 🚀 Installation & Usage

```bash
git clone https://github.com/cyyyp100/Detection_accidents.git
cd Detection_accidents

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install torch torchvision opencv-python numpy tqdm pandas
```

> No `requirements.txt` is committed — the list above covers the actual imports used across the training/inference scripts.

### Data layout expected by the scripts

```text
Code/data/
├── train-data/
│   ├── pos/   # accident videos
│   └── neg/   # non-accident videos
└── test-data/ # unlabeled videos for inference
```

> The `data/` folder itself is **not included** in this repository (likely excluded as a large binary dataset) — you'll need to populate it with your own video files matching this layout before running the scripts.

### Train the final model

```bash
cd Code
python CNN_RNN.py
```

### Run inference on the test set

```bash
python inference_CNN_RNN.py          # writes test_predictions.csv
python threshold.py                  # optional: F1-optimal threshold search on validation
python transfo.py                    # test_predictions.csv → submission.csv
```

Earlier baselines (`reste/ResNet18.py`, `reste/Resnet50_tranformer.py`, `reste/Opti.py`) and their matching `inference_*.py` scripts can be run the same way for comparison.

---

## 🔭 Limitations & Future Work

Straight from the report's conclusion:

- **Adaptive sampling** — densify frame sampling around high-motion instants instead of a fixed stride, to reduce the risk of missing a very short accident.
- **Threshold calibration** — the final model still decides at the default `0.5` cutoff; calibrating the decision threshold directly on F1 (as already implemented for the Transformer variant in `threshold.py`) could improve results further.
- **Multi-clip fusion** — combine predictions from the beginning/middle/end of a video to reduce the risk of missing the accident window entirely.
- **Stronger validation protocol** — cross-validation or a stricter temporal split (rather than a single stratified split) would increase confidence in generalization, depending on how the underlying dataset is structured (e.g. multiple clips from the same source event).
- Repository hygiene: no `.gitignore` (tracked `__pycache__/`, `.DS_Store`), no `requirements.txt`, no license.

---

## 📄 Citation

The full methodology, hyperparameter rationale, and result interpretation are documented in the accompanying report:

```bibtex
@techreport{detectionaccidents2026,
  title  = {Rapport détaillé de projet — Analyse de séquences vidéo par Deep Learning},
  author = {Vial, Cyprien},
  year   = {2026},
  month  = {January},
  howpublished = {\url{https://github.com/cyyyp100/Detection_accidents}}
}
```

## 📝 License

No license is currently declared in this repository. Since this is an academic/research project, adding an explicit license (e.g. MIT, or CC BY-NC 4.0 for non-commercial use) is recommended before any external distribution or reuse.

---

<div align="center">
<sub>Generated from <code>Detection_accidents_Rapport.pdf</code> and the scripts in <code>Code/</code> and <code>reste/</code>.</sub>
</div>
