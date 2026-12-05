# Task-Stratified Temporal Segmentation and Selection for Respiratory Sound Processing

This repository contains the source code, patient-level data splits, evaluation scripts, and archived out-of-fold (OOF) predictions accompanying the manuscript:

> **A Task-Stratified Methodological Analysis of Fixed-Window, Adaptive, Physiology-Based, and Learned Temporal Segmentation for Respiratory Sound Processing**  
> Supriya B Rao and Sonia Maria D’Souza  
> *New Horizon College of Engineering, Bengaluru / Visvesvaraya Technological University, Belagavi, Karnataka, India*

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![DOI](https://img.shields.io/badge/Zenodo-DOI%20Pending-blue.svg)](#citation)

---

## Overview

Automated respiratory sound analysis relies on partitioning continuous auscultation recordings into meaningful temporal units—fixed windows, complete respiratory cycles, local acoustic-activity proposals, or recording-level pooled features. This repository provides a transparent, task-stratified audit of our implemented portfolio across two public respiratory sound corpora, including negative results and acquisition-confound analyses:

1. **Cycle / Breath-Interval Detection (ICBHI 2017)**
   - **Fixed-window baselines:** Non-overlapping (1 s, 2 s, 5 s, 8 s), overlapping (2 s / 1 s hop), and validation-tuned (3 s / 25% overlap).
   - **ARCE / ARCE-HA / ARCE-HS family (HS1–HS6, HS-final):** Envelope-based, hybrid hysteresis, period-aware valley splitting, relative-SNR gating, gap rescue, boundary extension, and onset-chain dynamic programming.
   - **Lung Beat:** Template-matching phase-locked loop (PLL) for four-phase breath tracking and valley-snapped cycle boundary refinement.
   - **Q-CAST (v0.1, v0.2, v1.0):** Quality-conditioned deep temporal boundary detector (gated log-mel + Conv1D + BiGRU) with validation-calibrated decoding.
2. **Local Acoustic-Activity Proposals (Asthma Detection Dataset: Version 2)**
   - **NAALSS (v1–v7):** Label-free, noise-aware adaptive activity segmentation using local median/MAD noise floors, hysteresis, and valley-aware duration capping.
3. **Recording-Level Selection & Pooling (Asthma Detection Dataset: Version 2)**
   - **AI-Hybrid:** Patient-grouped 5-fold cross-validation comparing `Fixed 1 s`, `Whole recording`, `DASS`, `dense_stats`, `unsup_BoAW`, `Hybrid`, and `REINFORCE` (`rl_select`) alongside a metadata-only confounding audit.

---

## Repository Structure

```text
.
├── code/
│   ├── arce_ha_experiment.py          # Base preprocessing, frozen ARCE, ARCE-HA, valley detector
│   ├── arce_hs_experiment.py          # Period-aware valley splitting (ARCE-HS)
│   ├── arce_hs2_experiment.py         # Relative-SNR gate (ARCE-HS2)
│   ├── arce_hs3_experiment.py         # Gap rescue + boundary extension (ARCE-HS3)
│   ├── arce_hs_final_improved.py      # 5-fold patient-grouped CV protocol (ARCE-HS-final)
│   ├── ARCE_FINAL_EVALUATION.py       # Greedy one-to-one IoU matching and bootstrap evaluation
│   ├── lbeat_engine.py                # Phase-locked Lung Beat tracker (ICBHI engine)
│   ├── lbeat_icbhi_eval.py            # ICBHI coverage, boundary alignment, and shifted-null evaluation
│   ├── lbeat_icbhi_debug.py           # 30-recording respiratory-rate debug check
│   ├── qcast_final_v1.py              # Q-CAST v1.0 model, training, validation calibration, and test eval
│   ├── ai_hybrid.py                   # 8-seed patient-grouped 5-class pooling & bootstrap comparison
│   └── dass.py                        # DASS inner-CV selection, window feature extraction, and utilities
├── splits/
│   ├── icbhi_dev_test_split.csv       # Patient-level dev/test split used in ARCE-HS experiments
│   ├── split_manifest.csv             # Disjoint 75/16/16 patient split for Q-CAST v1.0 (seed 7301)
│   └── five_class_folds.csv           # 205-group patient-wise 5-fold assignments (seeds 0–7)
├── results/
│   ├── scorecard_test.csv             # Held-out test metrics (ARCE-HS3)
│   ├── bootstrap_comparison.csv       # 2,000-replicate patient-cluster bootstrap CIs
│   ├── run_settings.json              # Selected sweep hyperparameters and script hashes
│   ├── benchmark_summary.json         # Q-CAST v1.0 validation and test summary
│   ├── training_history.csv           # Q-CAST v1.0 15-epoch training/validation curves
│   ├── test_recording_metrics.csv     # Per-recording Q-CAST v1.0 vs. fixed-window counts
│   └── oof_predictions_seed0.csv      # Out-of-fold predictions for AI-Hybrid
└── README.md
```

---

## Datasets

Raw audio files are not redistributed in this repository. Please download the two public datasets directly from their official sources:

1. **ICBHI 2017 Respiratory Sound Database** (920 recordings, 126 subjects, 6,898 annotated respiratory cycles)  
   - Source: [https://bhichallenge.med.auth.gr/](https://bhichallenge.med.auth.gr/)
2. **Asthma Detection Dataset: Version 2** (1,211 recordings across 5 classes: asthma 288, bronchial 104, COPD 401, healthy 133, pneumonia 285)  
   - Source: [https://www.kaggle.com/datasets/mohammedtawfikmusaed/asthma-detection-dataset-version-2](https://www.kaggle.com/datasets/mohammedtawfikmusaed/asthma-detection-dataset-version-2)

---

## Installation

Python 3.10+ is recommended. Install the required dependencies:

```bash
pip install numpy scipy pandas scikit-learn librosa soundfile torch
```

---

## Reproducing the Principal Experiments

### 1. ARCE-HS3 Cycle Detection (ICBHI 2017)
Evaluates frozen ARCE, ARCE-HS2, ARCE-HS3 (gap rescue + boundary extension), valley detection, and fixed 2 s / 1 s windows on the 66-patient held-out split with 2,000 patient-cluster bootstrap replicates:

```bash
python code/arce_hs3_experiment.py --data "/path/to/ICBHI/audio_and_txt_files"
```

### 2. Lung Beat Phase-Locked Tracking (ICBHI 2017)
Evaluates cycle coverage ($\ge 50\%$ overlap), boundary alignment within $\pm 0.3\text{ s}$ against a shifted-reference null model, and downstream ICBHI classification (`denoise=none` reproduces the reported 6,099 breaths, 96% coverage, 64% any-boundary, 34% onset-only, and 38% / 18% null results):

```bash
python code/lbeat_icbhi_eval.py --data "/path/to/ICBHI/audio_and_txt_files" --denoise none --jobs 4
```

### 3. Q-CAST v1.0 Deep Cycle Detection (ICBHI 2017)
Trains Q-CAST v1.0 on the 75-patient training split, calibrates the decoder and fixed-window baseline on the 16-patient validation split (selecting 3 s / 25% overlap), and evaluates once on the disjoint 16-patient (63-recording) test split at $\text{IoU} = 0.5$:

```bash
python code/qcast_final_v1.py --data "/path/to/ICBHI/audio_and_txt_files" --mode train_eval
```

### 4. AI-Hybrid Five-Class Pooling & Confounding Audit (Asthma Detection Dataset v2)
Runs 8-seed patient-grouped 5-fold cross-validation (`--highpass 0`) with 1,000-replicate paired patient-cluster bootstrapping across all 205 inferred `(class, P-id)` groups:

```bash
python code/ai_hybrid.py \
  --input "/path/to/Asthma Detection Dataset Version 2" \
  --output "./ai_hybrid_out" \
  --seeds 8 \
  --highpass 0 \
  --bootstrap 1000
```

---

## Summary of Principal Findings

| Track / Dataset | Method | Key Metric | Comparator / Baseline | Main Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Cycle Detection** (ICBHI 2017) | ARCE-HS3 (Sweep 1) | Micro-F1@0.3 = **0.714**; F1@0.5 = **0.352** | Fixed 2 s / 1 s: **0.492** (@0.3), **0.399** (@0.5) | Gains reverse under strict IoU 0.5 due to end-boundary error (0.763 s vs. 0.593 s). |
| **Cycle Tracking** (ICBHI 2017) | Lung Beat (`denoise=none`) | **96%** coverage; **64%** boundary $\le 0.3\text{ s}$ | Shifted null: **38%**; ICBHI score **0.505–0.508** vs. Fixed 2 s **0.511** | High cycle coverage does not automatically improve downstream classification. |
| **Deep Cycle Detection** (ICBHI 2017) | Q-CAST v1.0 | Micro-F1@0.5 = **0.479** (662 FPs) | Val-tuned Fixed 3 s / 25%: **0.721** (172 FPs) | Underperforms tuned fixed baseline ($\Delta = -0.242$, 95% CI $[-0.323, -0.156]$). |
| **Activity Proposals** (Asthma v2) | NAALSS v7 | **6,205** candidates (**5,344** episodes) | Fixed 1 s: **7,201** windows | Sub-cycle bursts (median 0.13–0.14 s); no cycle ground truth available. |
| **Classification Pooling** (Asthma v2) | AI-Hybrid (`nohp`, 8 seeds) | BA = **0.767** ($\Delta = +0.008$, 95% CI $[-0.014, +0.036]$) | Fixed 1 s BA = **0.759**; Metadata-only BA = **0.664** | Non-significant pooling gain; strong sample-rate confounding ($\chi^2 = 511.29$, Cramér's $V = 0.650$). |

---

## Citation

If you use this code, patient splits, or evaluation scripts in your research, please cite:

```bibtex
@article{rao2026respiratory,
  title   = {A Task-Stratified Methodological Analysis of Fixed-Window, Adaptive, Physiology-Based, and Learned Temporal Segmentation for Respiratory Sound Processing},
  author  = {Rao, Supriya B and D'Souza, Sonia Maria},
  journal = {Submitted to MDPI},
  year    = {2026},
  doi     = {[![DOI](https://zenodo.org/badge/github/1484455544.svg)](https://doi.org/10.5281/zenodo.24860307)}
}
```

## License

This repository is released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.

## Contact

For questions regarding the code or experimental archives, please contact **Supriya B Rao** (`supriyabrao@gmail.com`).
