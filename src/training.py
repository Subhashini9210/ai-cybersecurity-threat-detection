from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def build_pipeline(
    feature_frame: pd.DataFrame,
    classifier,
) -> Pipeline:
    numeric_columns = feature_frame.select_dtypes(include="number").columns.tolist()
    categorical_columns = [
        column
        for column in feature_frame.columns
        if column not in numeric_columns
    ]

    transformers = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )

    preprocessing = ColumnTransformer(transformers=transformers)
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", classifier),
        ]
    )


def train_and_compare(
    data: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[dict[str, dict], dict[str, Pipeline], pd.DataFrame]:
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")

    features = data.drop(columns=[target_column]).copy()
    target = data[target_column].copy()
    target = target.dropna()
    features = features.loc[target.index]

    if target.nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")
    if len(target) < 10:
        raise ValueError("At least 10 rows are required to train and evaluate models.")

    class_counts = target.value_counts()
    stratify = target if class_counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight="balanced",
        ),
    }

    results = {}
    trained_models = {}
    positive_class = sorted(target.unique().tolist(), key=str)[-1]

    for name, classifier in models.items():
        pipeline = build_pipeline(features, classifier)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        trained_models[name] = pipeline

        if len(target.unique()) == 2:
            precision = precision_score(
                y_test,
                predictions,
                average="binary",
                pos_label=positive_class,
                zero_division=0,
            )
            recall = recall_score(
                y_test,
                predictions,
                average="binary",
                pos_label=positive_class,
                zero_division=0,
            )
            f1 = f1_score(
                y_test,
                predictions,
                average="binary",
                pos_label=positive_class,
                zero_division=0,
            )
        else:
            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )

        results[name] = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": confusion_matrix(
                y_test,
                predictions,
                labels=sorted(target.unique().tolist(), key=str),
            ),
            "labels": sorted(target.unique().tolist(), key=str),
        }

    best_name = max(results, key=lambda name: results[name]["f1"])
    best_pipeline = trained_models[best_name]
    return results, trained_models, features.iloc[:0]


def save_model(model: Pipeline, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
