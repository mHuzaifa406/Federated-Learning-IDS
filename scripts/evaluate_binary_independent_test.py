"""Evaluate a binary federated IDS checkpoint on the CIC-IDS-2017 test split.

Label mapping:
    Original Label_id 0      -> Benign (0)
    Original Label_id 1..6   -> Attack (1)

Inference only: this script does not train, calibrate, tune thresholds, or
modify the supplied checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.ids_model import IntrusionDetectionMLP

LABEL_COLUMNS = {"Label_id", "Label", "Label_7class"}
BINARY_NAMES = {0: "Benign", 1: "Attack"}


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required metadata file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def evaluate_checkpoint(
    checkpoint_path: Path,
    test_dir: Path,
    normalization_metadata_path: Path,
    expected_records: int,
    expected_file_count: int,
    batch_size: int,
) -> dict[str, Any]:
    normalization = load_json(normalization_metadata_path)
    feature_names = normalization.get("features")
    if not isinstance(feature_names, list) or len(feature_names) != 78:
        raise ValueError("Normalization metadata must define the ordered 78-feature list.")

    class_mapping = normalization.get("classes")
    if not isinstance(class_mapping, dict) or len(class_mapping) != 7:
        raise ValueError("Normalization metadata must define all seven original classes.")
    original_class_names = {int(label): str(name) for name, label in class_mapping.items()}
    if set(original_class_names) != set(range(7)):
        raise ValueError("Original class mapping must contain Label_id values 0 through 6.")
    if original_class_names[0].strip().lower() != "benign":
        raise ValueError("Original Label_id 0 must map to Benign.")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_state_dict.")

    checkpoint_mapping = checkpoint.get("label_mapping")
    if checkpoint_mapping is not None:
        normalized_mapping = {
            str(name).strip().lower(): int(label)
            for name, label in checkpoint_mapping.items()
        }
        if normalized_mapping != {"benign": 0, "attack": 1}:
            raise ValueError(f"Unexpected checkpoint binary label mapping: {checkpoint_mapping}")

    model = IntrusionDetectionMLP(input_features=78, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    torch.set_num_threads(4)

    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")
    parquet_files = sorted(test_dir.glob("*.parquet"))
    if len(parquet_files) != int(expected_file_count):
        raise ValueError(
            f"Expected {expected_file_count} Parquet files, found {len(parquet_files)}."
        )

    original_y_parts: list[np.ndarray] = []
    prediction_parts: list[np.ndarray] = []
    attack_score_parts: list[np.ndarray] = []
    file_records: dict[str, int] = {}
    total_records = 0
    original_class_support = np.zeros(7, dtype=np.int64)

    for parquet_path in parquet_files:
        frame = pd.read_parquet(parquet_path)
        if "Label_id" not in frame.columns:
            raise ValueError(f"{parquet_path.name} has no Label_id column.")

        observed_features = [column for column in frame.columns if column not in LABEL_COLUMNS]
        if observed_features != feature_names:
            raise ValueError(
                f"Feature names/order in {parquet_path.name} do not match "
                "normalization_metadata.json."
            )

        x = frame[feature_names].to_numpy(dtype=np.float32, copy=True)
        original_y = frame["Label_id"].to_numpy(dtype=np.int64, copy=True)
        if len(original_y) == 0:
            raise ValueError(f"{parquet_path.name} contains no records.")
        if not np.isfinite(x).all():
            raise ValueError(f"{parquet_path.name} contains non-finite feature values.")
        if np.any((original_y < 0) | (original_y > 6)):
            raise ValueError(f"{parquet_path.name} contains labels outside 0..6.")

        predictions_for_file: list[np.ndarray] = []
        attack_scores_for_file: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(original_y), int(batch_size)):
                batch_x = torch.from_numpy(x[start:start + int(batch_size)])
                logits = model(batch_x)
                if logits.ndim != 2 or logits.shape[1] != 2:
                    raise ValueError(
                        f"Checkpoint produced unexpected output shape: {tuple(logits.shape)}"
                    )
                probabilities = torch.softmax(logits, dim=1)
                predictions_for_file.append(
                    torch.argmax(logits, dim=1).cpu().numpy().astype(np.int64)
                )
                attack_scores_for_file.append(
                    probabilities[:, 1].cpu().numpy().astype(np.float64)
                )

        predictions = np.concatenate(predictions_for_file)
        attack_scores = np.concatenate(attack_scores_for_file)
        original_y_parts.append(original_y)
        prediction_parts.append(predictions)
        attack_score_parts.append(attack_scores)
        original_class_support += np.bincount(original_y, minlength=7)
        total_records += int(len(original_y))
        file_records[parquet_path.name] = int(len(original_y))

        del frame, x, original_y, predictions, attack_scores
        del predictions_for_file, attack_scores_for_file

    if total_records != int(expected_records):
        raise ValueError(
            f"Expected {expected_records:,} test records, evaluated {total_records:,}."
        )

    original_y = np.concatenate(original_y_parts)
    y_true = (original_y != 0).astype(np.int64)
    y_pred = np.concatenate(prediction_parts)
    y_score = np.concatenate(attack_score_parts)
    labels = np.array([0, 1], dtype=np.int64)
    if not np.isfinite(y_score).all() or np.any((y_score < 0) | (y_score > 1)):
        raise ValueError("Model attack probabilities must be finite and within [0, 1].")

    # Exact summary areas are calculated from all test records. Curves are
    # thinned only for compact JSON storage and plotting.
    roc_auc = float(roc_auc_score(y_true, y_score))
    average_precision = float(average_precision_score(y_true, y_score))
    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_score, drop_intermediate=True)
    pr_precision, pr_recall, _ = precision_recall_curve(y_true, y_score)

    def compact_curve(x_values: np.ndarray, y_values: np.ndarray, max_points: int = 1001) -> dict[str, list[float]]:
        indices = np.unique(
            np.linspace(0, len(x_values) - 1, min(max_points, len(x_values)), dtype=int)
        )
        return {
            "x": x_values[indices].astype(float).tolist(),
            "y": y_values[indices].astype(float).tolist(),
        }

    roc_curve_points = compact_curve(fpr_curve, tpr_curve)
    pr_curve_points = compact_curve(pr_recall, pr_precision)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    expected_counts_raw = normalization.get("testing_class_counts", {})
    expected_counts = {
        int(class_mapping[name]): int(count)
        for name, count in expected_counts_raw.items()
        if name in class_mapping
    }
    observed_counts = {
        class_id: int(original_class_support[class_id])
        for class_id in range(7)
    }
    if expected_counts and observed_counts != expected_counts:
        raise ValueError(
            "Original test class counts do not match normalization metadata. "
            f"Observed={observed_counts}; expected={expected_counts}."
        )

    per_original_attack_category: dict[str, Any] = {}
    for class_id in range(1, 7):
        mask = original_y == class_id
        total = int(mask.sum())
        detected = int(np.count_nonzero(y_pred[mask] == 1))
        missed = total - detected
        per_original_attack_category[str(class_id)] = {
            "class_name": original_class_names[class_id],
            "support": total,
            "detected_as_attack": detected,
            "missed_as_benign": missed,
            "attack_recall": float(detected / total) if total else None,
        }

    binary_counts = {
        "Benign": int(original_class_support[0]),
        "Attack": int(original_class_support[1:].sum()),
    }
    if binary_counts["Benign"] != int(support[0]) or binary_counts["Attack"] != int(support[1]):
        raise RuntimeError("Binary totals do not match the original class counts.")

    return {
        "evaluation": "binary_independent_test_checkpoint_evaluation",
        "binary_label_mapping": {
            "original_Label_id_0": "Benign (0)",
            "original_Label_id_1_to_6": "Attack (1)",
        },
        "test_set_used_for_training_or_calibration": False,
        "test_split_history_note": (
            "The split was not used by the binary training or calibration runs. "
            "It was examined in earlier seven-class project analyses, so describe it "
            "as a held-out binary evaluation split, not as historically unseen."
        ),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_round": checkpoint.get("round"),
        "training_seed": checkpoint.get("training_seed"),
        "device": "cpu",
        "test_directory": str(test_dir),
        "test_files": file_records,
        "test_records": int(total_records),
        "number_of_features": 78,
        "number_of_binary_classes": 2,
        "binary_class_counts": binary_counts,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "roc_curve_points": roc_curve_points,
        "precision_recall_curve_points": pr_curve_points,
        "per_binary_class_metrics": {
            BINARY_NAMES[index]: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index in range(2)
        },
        "benign_false_alarm_count": fp,
        "benign_false_alarm_rate": float(fp / support[0]) if support[0] else None,
        "attack_to_benign_missed_count": fn,
        "attack_to_benign_missed_rate": float(fn / support[1]) if support[1] else None,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "confusion_matrix_rows_true_columns_predicted": matrix.astype(int).tolist(),
        "per_original_attack_category": per_original_attack_category,
        "interpretation_note": (
            "Inference-only evaluation of the supplied binary checkpoint. "
            "Do not use these results to tune the model or defense threshold."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument(
        "--test-dir",
        default=str(PROJECT_ROOT / "data" / "processed" / "normalized_v1" / "test"),
    )
    parser.add_argument(
        "--normalization-metadata",
        default=str(
            PROJECT_ROOT / "data" / "processed" / "normalized_v1"
            / "normalization_metadata.json"
        ),
    )
    parser.add_argument(
        "--data-config",
        default=str(PROJECT_ROOT / "configs" / "data_config.json"),
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be a positive integer.")

    config = load_json(Path(args.data_config).resolve())
    expected_records = int(config["data"]["expected_records"]["test_total"])
    expected_files = int(config["data"]["test_file_count"])

    output_dir = Path(args.output_dir).resolve()
    output_path = output_dir / "binary_independent_test_metrics.json"
    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}. Choose a new --output-dir."
        )

    summary = evaluate_checkpoint(
        Path(args.checkpoint).resolve(),
        Path(args.test_dir).resolve(),
        Path(args.normalization_metadata).resolve(),
        expected_records,
        expected_files,
        args.batch_size,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved binary independent-test metrics: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
