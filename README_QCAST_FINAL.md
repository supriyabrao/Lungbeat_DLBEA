# Q-CAST v1.0 — Quality-Gated, Validation-Calibrated Respiratory-Cycle Segmentation

## Status

This is a research implementation, not a clinically validated system and not proof of superiority. It passed a synthetic-data train/predict smoke test in this environment. It has **not** been trained on the user's ICBHI files in this environment.

## What changed from Q-CAST v0.2

1. **Explicit quality-gated feature fusion.** The model separates log-mel features from five recording-quality descriptors (local RMS, spectral flatness, low-frequency power ratio, clipping fraction and positive spectral flux). A learned gate modulates the acoustic feature stream.
2. **Focal boundary/activity losses with bounded heteroscedastic uncertainty.** This emphasizes sparse boundary targets and hard false-positive frames while retaining a model-derived uncertainty output. The uncertainty score is not a calibrated probability.
3. **Recording-balanced chunk sampling.** Each recording receives approximately equal total sampling weight so longer WAV files do not dominate training solely because they produce more chunks.
4. **Variable cycle duration.** The maximum decoder duration is derived from the training annotations (99.5th percentile with margin, capped at 16 seconds) rather than assuming every cycle is at most five seconds.
5. **Validation-only calibration.** Activity threshold, boundary threshold, gap merging and minimum duration are selected using validation patients. A fixed-window baseline is separately tuned on validation over multiple window lengths and overlaps.
6. **Patient-cluster evaluation.** The test report includes macro/micro metrics, patient-macro F1 and a patient-cluster bootstrap interval for the micro-F1 difference.
7. **Prior test-patient exclusion.** The CLI accepts patient IDs to exclude from *all* new splits. The recommended command excludes the 19 patients used in the previous Q-CAST v0.1/v0.2 test reports, keeping them out of the new train, validation and test sets.

## Dependencies

```powershell
& "C:\Users\supri\AppData\Local\Programs\Python\Python312\python.exe" -m pip install numpy scipy pandas soundfile torch
```

## Recommended training command (user's confirmed ICBHI path)

Save `qcast_final_v1.py` in:

`C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA`

You can either run the following PowerShell command as one line, or download `RUN_QCAST_FINAL_TRAIN.ps1` from the package into your project folder and execute it with PowerShell.

```powershell
& "C:\Users\supri\AppData\Local\Programs\Python\Python312\python.exe" "C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\qcast_final_v1.py" --mode train --data-root "C:\Users\supri\Desktop\my_dataset\Obstructive\COPD,LRTI,URTI\ICBHI_final_database\ICBHI_final_database" --output-dir "C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\comparison_results\QCAST_FINAL_V1" --recursive --epochs 30 --batch-size 8 --device auto --lr 0.00006 --early-stopping-patience 7 --seed 7301 --exclude-patients "114,116,129,141,154,165,166,171,172,174,177,180,183,201,208,211,214,215,222"
```

The exclusion list corresponds to the 19 patient IDs appearing in the previously reported held-out test set. Those patients will be excluded entirely from this new experiment, rather than being reassigned to training or validation. The model checkpoint is selected using validation patient-macro F0.5 (tie-break F1), then decoder and fixed-window settings are calibrated on validation only.

### Expected annotations

The ICBHI directory should contain WAV recordings and same-stem TXT files. The first two columns of each TXT file must be cycle start and end times in seconds. The script checks and parses these sidecars.

## Outputs

- `qcast_model.pt` — checkpoint with model, feature configuration and validation-calibrated decoder settings.
- `training_history.csv`, `training_selection.json` — train/validation loss, patient-balanced validation F0.5/F1 and selected epoch.
- `split_manifest.csv` — patient and recording assignment, including excluded patients.
- `validation_decoder_search.csv` — Q-CAST decoder configurations scored on validation only.
- `validation_fixed_baseline_search.csv` — fixed-window duration/overlap candidates scored on validation only.
- `validation_calibration.json` — selected Q-CAST and fixed-baseline settings.
- `test_predictions.csv` — predicted respiratory-cycle intervals for held-out patients.
- `test_recording_metrics.csv` — recording-level Q-CAST, validation-selected fixed-window and fixed-1-second metrics.
- `benchmark_summary.json` — aggregate results and patient-cluster bootstrap interval.

## Predict on Asthma Detection Dataset V2

Only after training succeeds, use the checkpoint created above:

```powershell
& "C:\Users\supri\AppData\Local\Programs\Python\Python312\python.exe" "C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\qcast_final_v1.py" --mode predict --data-root "C:\Users\supri\Desktop\obstructive_a\1\Asthma Detection Dataset Version 2" --output-dir "C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\comparison_results\QCAST_FINAL_ASTHMA_PREDICTIONS" --recursive --checkpoint "C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\comparison_results\QCAST_FINAL_V1\qcast_model.pt" --device auto
```

This produces predictions but does not measure accuracy on the asthma dataset. For accuracy claims on that domain, obtain expert reference cycle boundaries for a representative patient-independent subset.

## Interpretation protocol

- Primary matching: one-to-one Hungarian matching with temporal IoU >= 0.50.
- Q-CAST decoder thresholds and fixed-window size/overlap are selected on validation patients only.
- Test patients are not used for threshold selection.
- Compare Q-CAST with the **validation-selected fixed-window baseline**, not only with a 1-second/no-overlap configuration.
- Inspect `qcast_vs_validation_selected_fixed_patient_bootstrap` in `benchmark_summary.json`. A positive point estimate whose 95% patient-bootstrap interval crosses zero is not strong evidence of superiority.
- Review boundary MAE and false-positive counts alongside F1. Better recall alone is not sufficient.
- If the new test set is small, obtain an external cohort or a second independent annotated dataset before publication.

## Research positioning (do not claim novelty without a dedicated review)

Related work already includes:

- LUNAR (2025), a raw-signal CNN framework with a Respiratory Periodicity Awareness Module; it reports strong results on its HF_Lung_V1 test dataset and cross-dataset evaluation. This makes generic periodicity-aware CNN claims insufficient as a novelty argument.
- AUDAS (2022), a context-aware variable-window method that scores candidate segments with a classifier and uses dynamic programming to select partitions. It evaluates downstream disease-classification utility as well as segmentation utility.
- Jácome et al. (2019), a spectrogram/Faster R-CNN breathing-phase detector compared with expert annotations.

The potentially differentiating Q-CAST implementation elements are the joint use of explicit acoustic-quality gating, uncertainty-aware boundary heads, validation-calibrated interval decoding, and patient-clustered comparison against a validation-selected fixed-window baseline. These elements are a **candidate contribution**, not proof of uniqueness. A formal novelty assessment requires comparison with the full LUNAR method and any available implementations, plus further literature and patent review.
