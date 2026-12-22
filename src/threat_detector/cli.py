"""Command-line training and prediction for tabular network-flow data."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split


BENIGN_LABELS = {"benign", "normal", "0"}


def _numeric_features(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    context: str,
) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{context} is missing required feature columns: {missing}")

    features = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        invalid = features.columns[~np.isfinite(values).all(axis=0)].tolist()
        raise ValueError(
            f"{context} has missing, non-numeric, or infinite values in: {invalid}"
        )
    return features


def train_model(
    frame: pd.DataFrame,
    label_column: str = "label",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train a random-forest classifier and return its artifact and metrics."""
    if label_column not in frame.columns:
        raise ValueError(f"Label column {label_column!r} was not found")
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.1 and 0.5")
    if frame[label_column].isna().any():
        raise ValueError(f"Label column {label_column!r} contains missing values")

    labels = frame[label_column].astype(str).str.strip()
    if labels.eq("").any():
        raise ValueError(f"Label column {label_column!r} contains empty values")
    class_count = labels.nunique()
    if class_count < 2:
        raise ValueError("Training data must contain at least two label classes")
    if labels.value_counts().min() < 2:
        raise ValueError("Each label class must have at least two rows")
    test_rows = int(np.ceil(test_size * len(labels)))
    if test_rows < class_count or len(labels) - test_rows < class_count:
        raise ValueError(
            "The train and test splits must each contain at least one row per class"
        )

    feature_columns = [
        column
        for column in frame.select_dtypes(include="number").columns
        if column != label_column
    ]
    if not feature_columns:
        raise ValueError("No numeric feature columns were found")
    features = _numeric_features(frame, feature_columns, context="Training data")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    training_counts = y_train.value_counts().sort_index().to_dict()
    artifact = {
        "model": model,
        "features": feature_columns,
        "label_column": label_column,
        "metadata": {
            "artifact_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "feature_columns": feature_columns,
            "classes": sorted(labels.unique().tolist()),
            "training_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "training_class_counts": training_counts,
            "test_size": test_size,
            "random_state": random_state,
            "versions": {
                "joblib": joblib.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "holdout_metrics": {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "macro_f1": float(f1_score(y_test, predictions, average="macro")),
            },
        },
    }
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "test_rows": int(len(y_test)),
        "train_rows": int(len(y_train)),
    }
    return artifact, metrics


def predict_frame(artifact: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Classify rows and return predictions with confidence and alert status."""
    feature_columns = artifact["features"]
    features = _numeric_features(frame, feature_columns, context="Prediction data")
    model = artifact["model"]
    probabilities = model.predict_proba(features)
    best_indices = probabilities.argmax(axis=1)
    predictions = model.classes_[best_indices]
    confidence = probabilities.max(axis=1)
    suspicious = [
        str(label).strip().casefold() not in BENIGN_LABELS for label in predictions
    ]
    return pd.DataFrame(
        {
            "prediction": predictions,
            "confidence": confidence,
            "is_suspicious": suspicious,
        }
    )


def evaluate_frame(
    artifact: dict[str, Any],
    frame: pd.DataFrame,
    label_column: str | None = None,
) -> dict[str, Any]:
    """Evaluate a trusted artifact against a separate labeled holdout dataset."""
    target_column = label_column or artifact["label_column"]
    if target_column not in frame.columns:
        raise ValueError(f"Label column {target_column!r} was not found")
    if frame[target_column].isna().any():
        raise ValueError(f"Label column {target_column!r} contains missing values")

    labels = frame[target_column].astype(str).str.strip()
    if labels.eq("").any():
        raise ValueError(f"Label column {target_column!r} contains empty values")

    predictions = predict_frame(
        artifact,
        frame.drop(columns=[target_column]),
    )
    predicted_labels = predictions["prediction"].astype(str)
    return {
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "macro_f1": float(f1_score(labels, predicted_labels, average="macro")),
        "classification_report": classification_report(
            labels,
            predicted_labels,
            output_dict=True,
            zero_division=0,
        ),
        "test_rows": int(len(labels)),
        "label_class_counts": labels.value_counts().sort_index().to_dict(),
    }


def _train(args: argparse.Namespace) -> None:
    frame = pd.read_csv(args.input)
    artifact, metrics = train_model(
        frame,
        label_column=args.label_column,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    model_path = Path(args.model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    print(json.dumps({"model": str(model_path), **metrics}, indent=2))


def _predict(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    results = predict_frame(artifact, frame)
    results.to_csv(args.output, index=False)
    print(
        json.dumps(
            {
                "rows": len(results),
                "suspicious_rows": int(results["is_suspicious"].sum()),
                "output": str(args.output),
            },
            indent=2,
        )
    )


def _evaluate(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    metrics = evaluate_frame(
        artifact,
        frame,
        label_column=args.label_column,
    )
    print(json.dumps(metrics, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="threat-detector",
        description="Train and run a defensive network-flow classifier.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train a model from labeled CSV")
    train_parser.add_argument("--input", required=True, help="Labeled flow CSV")
    train_parser.add_argument(
        "--label-column", default="label", help="Name of the target column"
    )
    train_parser.add_argument(
        "--model", default="artifacts/threat-detector.joblib", help="Model output path"
    )
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--random-state", type=int, default=42)
    train_parser.set_defaults(handler=_train)

    predict_parser = commands.add_parser(
        "predict", help="Classify an unlabeled flow CSV"
    )
    predict_parser.add_argument("--input", required=True, help="Flow CSV to classify")
    predict_parser.add_argument(
        "--model", default="artifacts/threat-detector.joblib", help="Saved model path"
    )
    predict_parser.add_argument("--output", required=True, help="Prediction CSV path")
    predict_parser.set_defaults(handler=_predict)

    evaluate_parser = commands.add_parser(
        "evaluate",
        help="Evaluate a saved model on a separate labeled dataset",
    )
    evaluate_parser.add_argument(
        "--input",
        required=True,
        help="Separate labeled holdout CSV",
    )
    evaluate_parser.add_argument(
        "--model",
        default="artifacts/threat-detector.joblib",
        help="Saved model path",
    )
    evaluate_parser.add_argument(
        "--label-column",
        default=None,
        help="Name of the holdout target column (defaults to the training label)",
    )
    evaluate_parser.set_defaults(handler=_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
