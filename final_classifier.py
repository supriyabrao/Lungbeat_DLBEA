"""
LungBeat Final Integrated Classifier
====================================

Purpose
-------
Run inference on a new lung-sound WAV file using the already-trained
disease-specific specialist models.

Important
---------
This is a hierarchical / specialist architecture, NOT an artificially
constructed six-class softmax classifier.

The branch-specific models were trained under different data/evaluation
protocols, so their probabilities are retained as branch evidence.

Usage
-----
python final_classifier.py --audio "C:\\path\\sample.wav"

Optional:
python final_classifier.py --audio "sample.wav" --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

INFECTIOUS_ROOT = Path(r"D:\infectious")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Existing selected specialist models
MODEL_CONFIG = {
    "obstructive": {
        "name": "CNN-BiLSTM",
        "checkpoint": PROJECT_ROOT / "models" / "cnn_bilstm_best.pth",
        "classes": ["Healthy", "Asthma", "COPD"],
    },

    "pleural": {
        "name": "ResNet18",
        "checkpoint": PROJECT_ROOT / "models" / "pleural" /
                     "resnet18" / "best_resnet18_pleural.pth",
        "classes": ["Non-Pleural", "Pleural"],
    },

    "restrictive_ild": {
        "name": "ResNet18",
        "checkpoint": PROJECT_ROOT / "models" / "Restrictive" /
                     "resnet18_best.pth",
        "classes": ["Non-ILD", "ILD"],
    },

    "vascular": {
        "name": "ResNet18",
        "checkpoint": PROJECT_ROOT / "models" / "vascular" /
                     "vascular_resnet18_best.pth",
        "classes": ["Non-Vascular", "Vascular"],
    },

    "neoplastic": {
        "name": "Group-Aware ResNet18",
        "checkpoint": PROJECT_ROOT /
                     "models" / "neoplastic" /
                     "best_neoplastic_resnet18.pth",
        "classes": ["Non-Neoplastic", "Neoplastic"],
    },

    "infectious": {
        "name": "CNN",
        "checkpoint": INFECTIOUS_ROOT /
                     "models" / "best_cnn.pth",
        "classes": ["Healthy", "Pneumonia", "COVID-19"],
    },
}


# ============================================================
# UTILITY
# ============================================================

def check_file(path: Path, description: str) -> bool:
    """Check that a required file exists."""
    if not path.exists():
        print(f"[WARNING] {description} not found:")
        print(f"          {path}")
        return False

    print(f"[OK] {description}: {path}")
    return True


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable softmax."""
    x = x - torch.max(x)
    return torch.softmax(x, dim=0)


def entropy(probabilities: np.ndarray) -> float:
    """Normalized entropy."""
    probabilities = np.asarray(probabilities, dtype=np.float64)

    probabilities = probabilities[
        probabilities > 0
    ]

    if len(probabilities) == 0:
        return 0.0

    e = -np.sum(probabilities * np.log(probabilities))

    if len(probabilities) <= 1:
        return 0.0

    return float(e / np.log(len(probabilities)))


# ============================================================
# AUDIO PREPROCESSING
# ============================================================

def load_audio(audio_path: str):
    """
    Load a WAV file.

    Uses librosa only for loading here.
    The exact feature transformation must remain consistent with
    the preprocessing used during training.
    """
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError(
            "librosa is required. Install with: pip install librosa"
        ) from exc

    audio, sr = librosa.load(
        audio_path,
        sr=16000,
        mono=True,
    )

    if audio.size == 0:
        raise ValueError("Audio file contains no samples.")

    return audio, sr


def make_logmel(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Create a log-Mel representation.

    NOTE:
    n_mels / hop_length / n_fft must match the settings used during
    model training. Adjust here only when your training configuration
    specifies different values.
    """
    import librosa

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=128,
        power=2.0,
    )

    logmel = librosa.power_to_db(
        mel,
        ref=np.max,
    )

    return logmel.astype(np.float32)


def prepare_tensor(logmel: np.ndarray) -> torch.Tensor:
    """
    Convert log-Mel image to a tensor.

    Output shape:
        [1, 1, frequency, time]
    """
    tensor = torch.from_numpy(logmel)

    tensor = tensor.unsqueeze(0).unsqueeze(0)

    return tensor.to(DEVICE)


# ============================================================
# MODEL IMPORT / LOADING
# ============================================================

def import_model_definitions():
    """
    Import the project's trained model definitions.

    The exact module names may differ in your project. We deliberately
    keep this isolated so the final classifier can use the same model
    definitions as training/evaluation without recreating them.
    """

    return {
        "cnn_bilstm": None,
        "resnet18": None,
        "cnn": None,
    }


def build_model(branch: str):
    """
    Build the architecture corresponding to the selected checkpoint.

    IMPORTANT:
    Your existing .pth files must be loaded using the SAME architecture
    used during training. Do not replace these classes with a different
    implementation.
    """

    defs = import_model_definitions()

    # --------------------------------------------------------
    # OBSTRUCTIVE CNN-BiLSTM
    # --------------------------------------------------------
    if branch == "obstructive":
        model_class = defs["cnn_bilstm"]

        if model_class is None:
            raise RuntimeError(
                "CNN-BiLSTM model definition is not connected yet. "
                "Import the exact class used by the existing "
                "CNN-BiLSTM training script."
            )

        return model_class(num_classes=3)

    # --------------------------------------------------------
    # RESNET18 BRANCHES
    # --------------------------------------------------------
    if branch in {
        "pleural",
        "restrictive_ild",
        "vascular",
        "neoplastic",
    }:
        model_class = defs["resnet18"]

        if model_class is None:
            raise RuntimeError(
                "ResNet18 definition is not connected yet. "
                "Import the exact ResNet18 implementation used by "
                "the corresponding training script."
            )

        number_of_classes = len(
            MODEL_CONFIG[branch]["classes"]
        )

        return model_class(num_classes=number_of_classes)

    # --------------------------------------------------------
    # INFECTIOUS CNN
    # --------------------------------------------------------
    if branch == "infectious":
        model_class = defs["cnn"]

        if model_class is None:
            raise RuntimeError(
                "Infectious CNN definition is not connected yet. "
                "Import the exact CNN class used by the Infectious "
                "training script."
            )

        return model_class(num_classes=3)

    raise ValueError(f"Unknown branch: {branch}")


def clean_state_dict(state_dict: Dict[str, Any]):
    """
    Remove common DataParallel prefix.
    """
    cleaned = {}

    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]

        cleaned[key] = value

    return cleaned


def load_checkpoint(branch: str):
    """Load an already-trained specialist model."""
    config = MODEL_CONFIG[branch]
    checkpoint = Path(config["checkpoint"])

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found for {branch}:\n{checkpoint}"
        )

    model = build_model(branch)

    checkpoint_data = torch.load(
        checkpoint,
        map_location=DEVICE,
    )

    if isinstance(checkpoint_data, dict):
        if "state_dict" in checkpoint_data:
            state_dict = checkpoint_data["state_dict"]
        elif "model_state_dict" in checkpoint_data:
            state_dict = checkpoint_data["model_state_dict"]
        else:
            state_dict = checkpoint_data
    else:
        state_dict = checkpoint_data.state_dict()

    state_dict = clean_state_dict(state_dict)

    missing, unexpected = model.load_state_dict(
        state_dict,
        strict=False,
    )

    if missing:
        print(
            f"[WARNING] Missing parameters for {branch}: "
            f"{len(missing)}"
        )

    if unexpected:
        print(
            f"[WARNING] Unexpected parameters for {branch}: "
            f"{len(unexpected)}"
        )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# SPECIALIST PREDICTION
# ============================================================

@torch.no_grad()
def predict_branch(
    model,
    branch: str,
    tensor: torch.Tensor,
) -> Dict[str, Any]:

    output = model(tensor)

    # Handle models returning tuples/lists
    if isinstance(output, (tuple, list)):
        output = output[0]

    if output.ndim > 1:
        output = output.squeeze(0)

    probabilities = softmax(output).detach().cpu().numpy()

    classes = MODEL_CONFIG[branch]["classes"]

    if len(probabilities) != len(classes):
        raise RuntimeError(
            f"{branch}: model returned {len(probabilities)} "
            f"probabilities but configuration expects "
            f"{len(classes)} classes."
        )

    best_index = int(np.argmax(probabilities))

    return {
        "model": MODEL_CONFIG[branch]["name"],
        "prediction": classes[best_index],
        "confidence": float(probabilities[best_index]),
        "probabilities": {
            classes[i]: float(probabilities[i])
            for i in range(len(classes))
        },
        "entropy": entropy(probabilities),
    }


# ============================================================
# FINAL DECISION ENGINE
# ============================================================

def make_final_report(
    branch_results: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Convert specialist evidence into a final structured report.

    This does NOT force unrelated disease branches into a single
    mutually-exclusive six-class probability distribution.
    """

    evidence = {}

    # --------------------------------------------------------
    # OBSTRUCTIVE
    # --------------------------------------------------------

    if "obstructive" in branch_results:
        obs = branch_results["obstructive"]

        evidence["Obstructive"] = {
            "prediction": obs["prediction"],
            "confidence": obs["confidence"],
            "probabilities": obs["probabilities"],
        }

    # --------------------------------------------------------
    # ILD
    # --------------------------------------------------------

    if "restrictive_ild" in branch_results:
        ild = branch_results["restrictive_ild"]

        ild_probability = ild["probabilities"].get(
            "ILD",
            0.0,
        )

        evidence["Restrictive/ILD"] = {
            "prediction": ild["prediction"],
            "confidence": ild["confidence"],
            "ILD_probability": ild_probability,
        }

    # --------------------------------------------------------
    # PLEURAL
    # --------------------------------------------------------

    if "pleural" in branch_results:
        pleural = branch_results["pleural"]

        evidence["Pleural"] = {
            "prediction": pleural["prediction"],
            "confidence": pleural["confidence"],
        }

    # --------------------------------------------------------
    # VASCULAR
    # --------------------------------------------------------

    if "vascular" in branch_results:
        vascular = branch_results["vascular"]

        evidence["Vascular"] = {
            "prediction": vascular["prediction"],
            "confidence": vascular["confidence"],
        }

    # --------------------------------------------------------
    # NEOPLASTIC
    # --------------------------------------------------------

    if "neoplastic" in branch_results:
        neo = branch_results["neoplastic"]

        evidence["Neoplastic"] = {
            "prediction": neo["prediction"],
            "confidence": neo["confidence"],
        }

    # --------------------------------------------------------
    # INFECTIOUS
    # --------------------------------------------------------

    if "infectious" in branch_results:
        inf = branch_results["infectious"]

        evidence["Infectious"] = {
            "prediction": inf["prediction"],
            "confidence": inf["confidence"],
            "probabilities": inf["probabilities"],
        }

    # --------------------------------------------------------
    # PRIMARY DECISION
    # --------------------------------------------------------

    candidates = []

    for disease, result in evidence.items():

        prediction = str(
            result.get("prediction", "")
        ).lower()

        confidence = float(
            result.get("confidence", 0.0)
        )

        if prediction in {
            "healthy",
            "non-pleural",
            "non-ild",
            "non-vascular",
            "non-neoplastic",
        }:
            continue

        if prediction in {
            "non-obstructive",
            "normal",
        }:
            continue

        candidates.append(
            {
                "disease": disease,
                "prediction": result["prediction"],
                "confidence": confidence,
            }
        )

    candidates.sort(
        key=lambda x: x["confidence"],
        reverse=True,
    )

    if candidates:
        final_candidate = candidates[0]

        final_prediction = final_candidate["prediction"]
        final_confidence = final_candidate["confidence"]
    else:
        final_prediction = "No positive disease finding"
        final_confidence = 0.0

    return {
        "final_prediction": final_prediction,
        "final_confidence": final_confidence,
        "branch_evidence": evidence,
        "ranked_positive_findings": candidates,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="LungBeat Final Integrated Classifier"
    )

    parser.add_argument(
        "--audio",
        required=True,
        help="Path to input WAV file",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON output",
    )

    parser.add_argument(
        "--branches",
        nargs="*",
        default=list(MODEL_CONFIG.keys()),
        help="Branches to execute",
    )

    args = parser.parse_args()

    audio_path = Path(args.audio)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found:\n{audio_path}"
        )

    print("=" * 70)
    print("LUNGBEAT FINAL INTEGRATED CLASSIFIER")
    print("=" * 70)
    print(f"Device : {DEVICE}")
    print(f"Audio  : {audio_path}")
    print()

    # --------------------------------------------------------
    # AUDIO
    # --------------------------------------------------------

    audio, sr = load_audio(str(audio_path))

    print(f"Sample rate : {sr}")
    print(f"Samples     : {len(audio)}")

    logmel = make_logmel(audio, sr)
    tensor = prepare_tensor(logmel)

    print(
        f"Log-Mel shape: {tuple(logmel.shape)}"
    )
    print()

    # --------------------------------------------------------
    # CHECK BRANCHES
    # --------------------------------------------------------

    active_branches = []

    for branch in args.branches:

        if branch not in MODEL_CONFIG:
            print(
                f"[WARNING] Unknown branch: {branch}"
            )
            continue

        checkpoint = MODEL_CONFIG[
            branch
        ]["checkpoint"]

        if checkpoint.exists():
            active_branches.append(branch)
        else:
            print(
                f"[WARNING] Checkpoint unavailable: "
                f"{checkpoint}"
            )

    if not active_branches:
        raise RuntimeError(
            "No specialist checkpoints were found."
        )

    # --------------------------------------------------------
    # RUN SPECIALISTS
    # --------------------------------------------------------

    branch_results = {}

    for branch in active_branches:

        print(
            f"Running {branch} "
            f"({MODEL_CONFIG[branch]['name']}) ..."
        )

        model = load_checkpoint(branch)

        result = predict_branch(
            model,
            branch,
            tensor,
        )

        branch_results[branch] = result

        print(
            f"  Prediction : {result['prediction']}"
        )

        print(
            f"  Confidence : "
            f"{result['confidence']:.4f}"
        )

        print()

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    report = make_final_report(
        branch_results
    )

    output = {
        "audio_file": str(audio_path),
        "device": str(DEVICE),
        "specialist_results": branch_results,
        "final_report": report,
    }

    # --------------------------------------------------------
    # SAVE RESULT
    # --------------------------------------------------------

    output_dir = PROJECT_ROOT / "final_classifier_outputs"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir /
        f"{audio_path.stem}_prediction.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            output,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print("=" * 70)
    print("FINAL RESULT")
    print("=" * 70)

    print(
        f"Prediction : "
        f"{report['final_prediction']}"
    )

    print(
        f"Confidence : "
        f"{report['final_confidence']:.4f}"
    )

    print()
    print("Branch evidence")
    print("-" * 70)

    for branch, result in branch_results.items():

        print(
            f"{branch:20s} "
            f"{result['prediction']:20s} "
            f"{result['confidence']:.4f}"
        )

    print()
    print(
        f"Saved result: {output_file}"
    )

    if args.json:
        print()
        print(json.dumps(
            output,
            indent=2,
        ))


if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print()
        print("=" * 70)
        print("CLASSIFIER ERROR")
        print("=" * 70)
        print(str(exc))
        sys.exit(1)