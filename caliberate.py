# ============================================================
# LUNGBEAT-DLBEA
# OBSTRUCTIVE CNN + BiLSTM
# PROBABILITY CALIBRATION USING VALIDATION SET
# ============================================================

import os
import json
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import log_loss

from cnn_bilstm_model import CNNBiLSTM


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

VALID_CSV = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "validation.csv"
)

FEATURE_ROOT = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "logmel"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "cnn_bilstm",
    "best_cnn_bilstm.pth"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "models",
    "cnn_bilstm"
)

CALIBRATION_JSON = os.path.join(
    OUTPUT_DIR,
    "temperature_calibration.json"
)

VALIDATION_PREDICTIONS_CSV = os.path.join(
    OUTPUT_DIR,
    "validation_calibration_predictions.csv"
)


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 16

LABEL_MAP = {
    "Healthy": 0,
    "Asthma": 1,
    "COPD": 2
}

CLASS_NAMES = [
    "Healthy",
    "Asthma",
    "COPD"
]

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 75)
print("LUNGBEAT-DLBEA")
print("OBSTRUCTIVE CNN + BiLSTM")
print("VALIDATION PROBABILITY CALIBRATION")
print("=" * 75)

print()
print("Device :", device)
print("Validation CSV :", VALID_CSV)
print("Feature Root   :", FEATURE_ROOT)
print("Model          :", MODEL_PATH)


# ============================================================
# VERIFY FILES
# ============================================================

if not os.path.exists(VALID_CSV):
    raise FileNotFoundError(
        f"Validation CSV not found:\n{VALID_CSV}"
    )

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )

if not os.path.isdir(FEATURE_ROOT):
    raise FileNotFoundError(
        f"Feature directory not found:\n{FEATURE_ROOT}"
    )


# ============================================================
# DATASET
# ============================================================

class LogMelValidationDataset(Dataset):

    def __init__(
        self,
        csv_file,
        feature_root
    ):
        self.df = pd.read_csv(
            csv_file
        )

        self.feature_root = feature_root

        required_columns = [
            "feature_path",
            "label"
        ]

        for column in required_columns:
            if column not in self.df.columns:
                raise ValueError(
                    f"Required column missing: {column}"
                )

    def __len__(self):

        return len(
            self.df
        )

    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[
            index
        ]

        relative_path = str(
            row["feature_path"]
        ).replace(
            "\\",
            os.sep
        )

        feature_path = os.path.join(
            self.feature_root,
            relative_path
        )

        if not os.path.exists(
            feature_path
        ):
            raise FileNotFoundError(
                f"Feature file not found:\n{feature_path}"
            )

        feature = np.load(
            feature_path
        )

        # Exact feature size used by the model
        if feature.shape != (
            128,
            128
        ):
            raise ValueError(
                f"Unexpected feature shape "
                f"{feature.shape}\n"
                f"File: {feature_path}"
            )

        feature = torch.tensor(
            feature,
            dtype=torch.float32
        )

        # Add channel dimension
        # 128 x 128 -> 1 x 128 x 128
        feature = feature.unsqueeze(
            0
        )

        label_name = str(
            row["label"]
        )

        if label_name not in LABEL_MAP:
            raise ValueError(
                f"Unknown label: {label_name}"
            )

        label = LABEL_MAP[
            label_name
        ]

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return (
            feature,
            label,
            label_name,
            relative_path
        )


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print()
print("=" * 75)
print("LOADING VALIDATION DATA")
print("=" * 75)

validation_dataset = LogMelValidationDataset(
    VALID_CSV,
    FEATURE_ROOT
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

validation_df = pd.read_csv(
    VALID_CSV
)

print()
print("Validation samples :", len(validation_dataset))

print()
print("Validation class distribution:")
print(
    validation_df["label"].value_counts()
)


# ============================================================
# VERIFY EXPECTED CLASSES
# ============================================================

expected_classes = {
    "Healthy",
    "Asthma",
    "COPD"
}

actual_classes = set(
    validation_df["label"].unique()
)

if actual_classes != expected_classes:
    raise ValueError(
        f"Unexpected validation classes.\n"
        f"Expected: {expected_classes}\n"
        f"Found   : {actual_classes}"
    )


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 75)
print("LOADING CNN + BiLSTM")
print("=" * 75)

model = CNNBiLSTM(
    num_classes=3
).to(
    device
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

if not isinstance(
    checkpoint,
    dict
):
    raise ValueError(
        "Unexpected checkpoint format."
    )

if "model_state_dict" not in checkpoint:
    raise ValueError(
        "Checkpoint does not contain "
        "'model_state_dict'."
    )

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print()
print("Model loaded successfully.")

if "epoch" in checkpoint:
    print(
        "Checkpoint epoch :",
        checkpoint["epoch"]
    )

if "validation_accuracy" in checkpoint:
    print(
        "Stored validation accuracy :",
        f"{checkpoint['validation_accuracy']:.4f}%"
    )


# ============================================================
# GENERATE VALIDATION LOGITS
# ============================================================

print()
print("=" * 75)
print("GENERATING VALIDATION LOGITS")
print("=" * 75)

all_logits = []
all_targets = []
all_labels = []
all_paths = []

with torch.no_grad():

    for (
        features,
        labels,
        label_names,
        feature_paths
    ) in validation_loader:

        features = features.to(
            device
        )

        logits = model(
            features
        )

        all_logits.append(
            logits.cpu()
        )

        all_targets.append(
            labels.cpu()
        )

        all_labels.extend(
            list(label_names)
        )

        all_paths.extend(
            list(feature_paths)
        )


logits = torch.cat(
    all_logits,
    dim=0
)

targets = torch.cat(
    all_targets,
    dim=0
)

y_true = targets.numpy()

raw_probabilities = (
    torch.softmax(
        logits,
        dim=1
    )
    .cpu()
    .numpy()
)

raw_predictions = np.argmax(
    raw_probabilities,
    axis=1
)


# ============================================================
# VALIDATION CHECK
# ============================================================

if len(y_true) != 128:
    raise ValueError(
        f"Expected 128 validation samples, "
        f"found {len(y_true)}"
    )

print()
print(
    "Validation inference completed."
)

print(
    "Logits shape  :",
    tuple(logits.shape)
)

print(
    "Probabilities :",
    raw_probabilities.shape
)


# ============================================================
# ECE
# ============================================================

def calculate_ece(
    probabilities,
    targets,
    number_of_bins=10
):

    confidences = np.max(
        probabilities,
        axis=1
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    correctness = (
        predictions == targets
    )

    ece = 0.0

    bin_edges = np.linspace(
        0.0,
        1.0,
        number_of_bins + 1
    )

    for i in range(
        number_of_bins
    ):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == number_of_bins - 1:
            mask = (
                (confidences >= lower)
                &
                (confidences <= upper)
            )
        else:
            mask = (
                (confidences >= lower)
                &
                (confidences < upper)
            )

        if not np.any(mask):
            continue

        bin_accuracy = np.mean(
            correctness[mask]
        )

        bin_confidence = np.mean(
            confidences[mask]
        )

        bin_fraction = (
            np.sum(mask)
            /
            len(targets)
        )

        ece += (
            bin_fraction
            *
            abs(
                bin_accuracy
                -
                bin_confidence
            )
        )

    return float(
        ece
    )


# ============================================================
# BRIER SCORE
# ============================================================

def multiclass_brier_score(
    probabilities,
    targets,
    number_of_classes
):

    one_hot = np.eye(
        number_of_classes
    )[targets]

    return float(
        np.mean(
            np.sum(
                (
                    probabilities
                    -
                    one_hot
                ) ** 2,
                axis=1
            )
        )
    )


# ============================================================
# RAW METRICS
# ============================================================

raw_accuracy = float(
    np.mean(
        raw_predictions == y_true
    )
)

raw_nll = float(
    log_loss(
        y_true,
        raw_probabilities,
        labels=[0, 1, 2]
    )
)

raw_brier = multiclass_brier_score(
    raw_probabilities,
    y_true,
    3
)

raw_ece = calculate_ece(
    raw_probabilities,
    y_true
)


# ============================================================
# TEMPERATURE SCALING
# ============================================================

print()
print("=" * 75)
print("OPTIMIZING TEMPERATURE")
print("=" * 75)

logits_device = logits.to(
    device
)

targets_device = targets.to(
    device
)

temperature = nn.Parameter(
    torch.ones(
        1,
        device=device
    )
)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.LBFGS(
    [temperature],
    lr=0.01,
    max_iter=100,
    tolerance_grad=1e-7,
    tolerance_change=1e-9
)


def closure():

    optimizer.zero_grad()

    positive_temperature = torch.clamp(
        temperature,
        min=0.05,
        max=20.0
    )

    loss = criterion(
        logits_device
        /
        positive_temperature,
        targets_device
    )

    loss.backward()

    return loss


optimizer.step(
    closure
)

T = float(
    torch.clamp(
        temperature,
        min=0.05,
        max=20.0
    )
    .detach()
    .cpu()
    .item()
)


# ============================================================
# CALIBRATED PROBABILITIES
# ============================================================

calibrated_probabilities = (
    torch.softmax(
        logits_device / T,
        dim=1
    )
    .detach()
    .cpu()
    .numpy()
)

calibrated_predictions = np.argmax(
    calibrated_probabilities,
    axis=1
)


# ============================================================
# CALIBRATED METRICS
# ============================================================

calibrated_accuracy = float(
    np.mean(
        calibrated_predictions
        ==
        y_true
    )
)

calibrated_nll = float(
    log_loss(
        y_true,
        calibrated_probabilities,
        labels=[0, 1, 2]
    )
)

calibrated_brier = multiclass_brier_score(
    calibrated_probabilities,
    y_true,
    3
)

calibrated_ece = calculate_ece(
    calibrated_probabilities,
    y_true
)


# ============================================================
# SAVE SAMPLE-LEVEL RESULTS
# ============================================================

prediction_output = pd.DataFrame(
    {
        "feature_path": all_paths,
        "true_label": all_labels,

        "raw_predicted_label": [
            CLASS_NAMES[i]
            for i in raw_predictions
        ],

        "raw_Healthy":
            raw_probabilities[:, 0],

        "raw_Asthma":
            raw_probabilities[:, 1],

        "raw_COPD":
            raw_probabilities[:, 2],

        "calibrated_predicted_label": [
            CLASS_NAMES[i]
            for i in calibrated_predictions
        ],

        "calibrated_Healthy":
            calibrated_probabilities[:, 0],

        "calibrated_Asthma":
            calibrated_probabilities[:, 1],

        "calibrated_COPD":
            calibrated_probabilities[:, 2]
    }
)

prediction_output.to_csv(
    VALIDATION_PREDICTIONS_CSV,
    index=False
)


# ============================================================
# SAVE CALIBRATION PARAMETERS
# ============================================================

calibration_results = {

    "model":
        "Obstructive CNN-BiLSTM",

    "model_path":
        MODEL_PATH,

    "validation_csv":
        VALID_CSV,

    "feature_root":
        FEATURE_ROOT,

    "classes":
        CLASS_NAMES,

    "validation_samples":
        int(len(y_true)),

    "validation_distribution": {
        "Healthy":
            int(np.sum(y_true == 0)),
        "Asthma":
            int(np.sum(y_true == 1)),
        "COPD":
            int(np.sum(y_true == 2))
    },

    "temperature":
        T,

    "raw": {
        "accuracy":
            raw_accuracy,
        "nll":
            raw_nll,
        "brier":
            raw_brier,
        "ece":
            raw_ece
    },

    "calibrated": {
        "accuracy":
            calibrated_accuracy,
        "nll":
            calibrated_nll,
        "brier":
            calibrated_brier,
        "ece":
            calibrated_ece
    }
}

with open(
    CALIBRATION_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        calibration_results,
        f,
        indent=4
    )


# ============================================================
# DISPLAY RESULTS
# ============================================================

print()
print("=" * 75)
print("CALIBRATION RESULTS")
print("=" * 75)

print()
print(
    f"Validation samples : {len(y_true)}"
)

print(
    f"Temperature        : {T:.6f}"
)

print()
print("RAW SOFTMAX")
print(
    f"Accuracy           : {raw_accuracy:.6f}"
)
print(
    f"NLL                : {raw_nll:.6f}"
)
print(
    f"Brier Score        : {raw_brier:.6f}"
)
print(
    f"ECE                : {raw_ece:.6f}"
)

print()
print("CALIBRATED")
print(
    f"Accuracy           : {calibrated_accuracy:.6f}"
)
print(
    f"NLL                : {calibrated_nll:.6f}"
)
print(
    f"Brier Score        : {calibrated_brier:.6f}"
)
print(
    f"ECE                : {calibrated_ece:.6f}"
)

print()
print("FILES SAVED")
print(
    f"Calibration JSON   : {CALIBRATION_JSON}"
)
print(
    f"Validation CSV     : {VALIDATION_PREDICTIONS_CSV}"
)

print()
print("=" * 75)
print("CALIBRATION COMPLETED SUCCESSFULLY")
print("=" * 75)
print()