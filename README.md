# Task-Stratified Temporal Segmentation and Selection for Respiratory Sound Processing

This repository contains the source code, patient-level data splits, evaluation scripts, and archived out-of-fold (OOF) predictions accompanying the manuscript:

> **A Task-Stratified Methodological Analysis of Fixed-Window, Adaptive, Physiology-Based, and Learned Temporal Segmentation for Respiratory Sound Processing**  
> Supriya B Rao and Sonia Maria D’Souza  
> *New Horizon College of Engineering, Bengaluru / Visvesvaraya Technological University, Belagavi, Karnataka, India*

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![DOI](https://zenodo.org/badge/github/1484455544.svg)](https://doi.org/10.5281/zenodo.24860307)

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
## Repository Structure

All scripts, manifests, and saved evaluation outputs are stored in the repository root and organized below by evaluation track:

```text
Lungbeat_DLBEA/
├── Documentation & Manifests
│   ├── README.md                          # Main repository overview
│   ├── README_QCAST_FINAL.md              # Q-CAST v1.0 documentation
│   ├── QCAST_FINAL_RESEARCH_NOTE.md       # Q-CAST research & protocol notes
│   ├── all_manifests.zip                  # Archived split & manifest files
│   ├── code_inventory.txt                 # Script inventory
│   └── full_project_code_inventory.csv    # Full project file inventory
│
├── 1. Third-Party Baseline (Ellis 2007 DP on ICBHI)
│   ├── eval_ellis_dp_icbhi.py             # librosa DP tracker + dev tuning + patient bootstrap
│   ├── ellis_dp_icbhi_summary.json        # Test-split summary & 95% CIs vs. Fixed 2 s / 1 s
│   └── ellis_dp_icbhi_test_per_recording.csv
│
├── 2. ARCE & ARCE-HS Family (ICBHI Cycle Detection)
│   ├── ARCE.py, arce1.py, NORMAL_ARCE.PY  # Base ARCE implementations
│   ├── arce_ha_experiment.py              # ARCE-HA multi-feature hysteresis
│   ├── arce_hs_experiment.py              # ARCE-HS (period-aware valley splitting)
│   ├── arce_hs2_experiment.py … arce_hs6_experiment.py
│   ├── arce_hs_final.py, arce_hs_final_improved.py
│   ├── arce_fair_eval.py                  # Development-tuned fixed baselines & fair comparison
│   ├── hs3_sweep_report.txt               # First HS3 development sweep (Table 3)
│   ├── hs3_sweep2_report.txt              # Second HS3 development sweep (Table 5)
│   ├── hs_summary.txt                     # Summary across HS3–HS6 & tuned fixed baselines
│   ├── candidate_*.py, crcs*.py, nms.py   # CLBM/CRCS candidate scoring & NMS utilities
│   └── arce_ha_manual_audit_sampler.py    # Manual audit clip sampler
│
├── 3. Lung Beat (Phase-Locked Breath-Cycle Tracking)
│   ├── lbeat_engine.py                    # Core phase-locked loop tracker (Table A4)
│   ├── lbeat_icbhi_eval.py                # ICBHI coverage, boundary & null-model evaluation
│   ├── lbeat_icbhi_debug.py               # 30-recording respiratory-rate debug check
│   ├── lbeat_diagnosis_test.py            # Patient-level obstructive AUC & device controls
│   ├── lungbeat_core.py, lungbeat_eval.py # Core & evaluation utilities
│   └── lungbeat_eval_{none,phase,all}.txt # Saved denoising ablation logs
│
├── 4. NAALSS (Noise-Aware Adaptive Activity Proposals)
│   ├── naalss.py                          # Base NAALSS prototype
│   ├── naalss_v2_adaptive.py … naalss_v7_final.py
│   ├── naalss_asthma_v2*.py               # Runs on the 1,211-recording five-class collection
│   └── naalss_v7_audio_integrity_audit*.py# Signal-quality & audio-integrity audits
│
├── 5. AI-Hybrid & Five-Class Classification Probe
│   ├── ai_hybrid.py                       # 8-seed group-wise CV (Fixed 1 s, dense_stats, BoAW, Hybrid, REINFORCE)
│   ├── dass.py                            # Weak-label DASS window selection
│   ├── _runner_4khz.py                    # 4-kHz resampling sensitivity check
│   ├── ai_hybrid_4khz_log.txt             # Saved 4-kHz re-run log
│   └── check_confound.py, leakage.py      # Metadata/sample-rate confounding & leakage checks
│
├── 6. Q-CAST (Quality-Conditioned Deep Cycle Detector)
│   ├── qcast_final_v1.py                  # Q-CAST v1.0 training, calibration & held-out evaluation
│   └── qcast_train.py, qcast_train_v02_stable.py
│
└── 7. Auxiliary Pipelines, Models & Unit Tests
    ├── train_dlbea.py, best_dlbea.pth     # DLBEA training & checkpoint
    ├── build_*_fusion*.py, run_*_fusion.py# Multi-branch fusion experiments
    ├── signal_processing.py, split_dataset.py, icbhi_eval.py
    └── test_*.py                          # Unit & diagnostic test scripts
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
  doi     = {10.5281/zenodo.24860307}
}
```

## License

This repository is released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.

## Contact

For questions regarding the code or experimental archives, please contact **Supriya B Rao** (`supriyabrao@gmail.com`).
