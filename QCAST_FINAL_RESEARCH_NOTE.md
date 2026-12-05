# Q-CAST v1.0: literature-grounded design and evaluation note

## Research motivation and scope

The goal is respiratory-cycle boundary detection in continuous lung auscultation recordings, not merely making shorter or longer clips. The ICBHI annotations provide start/end times for respiratory cycles and crackle/wheeze labels. ICBHI includes 920 recordings, 126 subjects and 6,898 annotated cycles; recordings are heterogeneous in site, equipment and sample rate. That heterogeneity makes patient-wise splitting and cross-device robustness important.

## Prior art that constrains novelty

### LUNAR (Computers in Biology and Medicine, 2025)

LUNAR directly processes raw lung auscultation signals and adds a Respiratory Periodicity Awareness Module to a CNN. Its abstract reports an AP of 0.880 and F1 of 0.894 on the HF_Lung_V1 test set, and describes validation across ICBHI and SNUCH_Lung. Therefore, Q-CAST must not claim that a CNN/temporal model or respiratory-periodicity awareness is itself novel.

### AUDAS (Smart Health, 2022)

AUDAS frames segmentation as context-aware variable-window selection: it scores candidate segments using a learned classifier and uses dynamic programming to select a rewarding non-overlapping partition. Its reported use case emphasizes downstream COPD/anomaly-classification utility under changing signal conditions. Dynamic variable-duration segmentation and context-dependent scoring are therefore established ideas.

### Jácome et al. (Sensors, 2019)

This work applies spectrogram-based Faster R-CNN object detection to inspiration and expiration phases and compares detections with expert annotations. It reported mean agreement of 97% for inspiration and 87% for expiration, with sensitivity/specificity measures. Deep learning for phase localization is established prior art.

## Q-CAST v1.0 implementation hypothesis

Q-CAST combines:

1. log-mel acoustic representations plus local quality descriptors;
2. explicit quality-conditioned gating between acoustic and quality feature streams;
3. temporal convolution/GRU representations;
4. separate activity, start-boundary and end-boundary outputs;
5. bounded heteroscedastic boundary uncertainty;
6. focal losses for sparse boundary and activity targets;
7. recording-balanced chunk sampling;
8. training-annotation-derived cycle-duration bounds;
9. validation-only decoder calibration and fixed-window baseline selection;
10. patient-cluster bootstrap of held-out micro-F1 difference.

This combined implementation is a candidate method. Whether the combination is novel or useful remains an empirical and literature-review question.

## Why this version changes the experiment

Q-CAST v0.2 used a single 1-second fixed-window baseline. ICBHI respiratory-cycle durations are variable and reported in the literature from approximately 0.2 to 16 seconds in some analyses, with a mean around 2.7 seconds in one database description. Thus, a 1-second/no-overlap baseline is not a sufficient representation of fixed-window segmentation. Q-CAST v1.0 tunes fixed window length and overlap on the validation partition, then freezes the setting before test evaluation.

The previous Q-CAST experiments used 19 held-out patients. Q-CAST v1.0 supports excluding those patient IDs from every new split so they are not recycled into training or validation after their test results have already been inspected.

## Claims discipline

A positive test F1 difference is not enough. The final claim should require:

- patient-independent evaluation;
- validation-only hyperparameter and decoder calibration;
- a fixed baseline selected on validation data;
- patient-cluster confidence intervals;
- strong precision/recall balance;
- low boundary error, not just cycle detection recall;
- external validation on a separate dataset, ideally HF_Lung_V1 or SNUCH_Lung if access and annotation definitions permit.

Do not equate cycle-level annotations with inspiration/expiration phase boundaries. ICBHI cycle labels mark complete respiratory-cycle intervals; phase-level claims require phase-specific annotations.
