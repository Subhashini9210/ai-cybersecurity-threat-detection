import numpy as np
import pandas as pd
import pytest
import joblib

from threat_detector.cli import evaluate_frame, main, predict_frame, train_model


@pytest.fixture
def labeled_flows():
    rng = np.random.default_rng(7)
    benign = pd.DataFrame(
        {
            "duration": rng.normal(1, 0.2, 30),
            "bytes_per_second": rng.normal(120, 15, 30),
            "label": "BENIGN",
        }
    )
    suspicious = pd.DataFrame(
        {
            "duration": rng.normal(8, 1, 30),
            "bytes_per_second": rng.normal(900, 80, 30),
            "label": "PORT_SCAN",
        }
    )
    return pd.concat([benign, suspicious], ignore_index=True)


def test_training_and_prediction_produce_suspicious_alerts(labeled_flows):
    artifact, metrics = train_model(labeled_flows)
    results = predict_frame(artifact, labeled_flows.iloc[[0, -1]].drop(columns="label"))

    assert metrics["train_rows"] + metrics["test_rows"] == len(labeled_flows)
    assert list(results.columns) == ["prediction", "confidence", "is_suspicious"]
    assert results["is_suspicious"].tolist() == [False, True]
    assert results["confidence"].between(0, 1).all()


def test_training_rejects_missing_feature_values(labeled_flows):
    labeled_flows.loc[0, "duration"] = np.nan

    with pytest.raises(ValueError, match="missing, non-numeric, or infinite"):
        train_model(labeled_flows)


def test_training_rejects_split_too_small_for_all_classes():
    frame = pd.DataFrame(
        {"duration": [1.0, 2.0, 3.0, 4.0], "label": ["BENIGN", "BENIGN", "SCAN", "SCAN"]}
    )

    with pytest.raises(ValueError, match="each contain at least one row per class"):
        train_model(frame, test_size=0.1)


def test_prediction_rejects_missing_feature_columns(labeled_flows):
    artifact, _ = train_model(labeled_flows)

    with pytest.raises(ValueError, match="missing required feature columns"):
        predict_frame(artifact, pd.DataFrame({"duration": [1.0]}))


def test_cli_trains_saves_and_predicts(tmp_path, labeled_flows, capsys):
    training_file = tmp_path / "training.csv"
    prediction_file = tmp_path / "flows.csv"
    model_file = tmp_path / "model.joblib"
    output_file = tmp_path / "predictions.csv"
    labeled_flows.to_csv(training_file, index=False)
    labeled_flows.drop(columns="label").iloc[[0, -1]].to_csv(
        prediction_file, index=False
    )

    assert main(
        ["train", "--input", str(training_file), "--model", str(model_file)]
    ) == 0
    assert model_file.exists()
    assert main(
        [
            "predict",
            "--input",
            str(prediction_file),
            "--model",
            str(model_file),
            "--output",
            str(output_file),
        ]
    ) == 0

    results = pd.read_csv(output_file)
    assert results["is_suspicious"].tolist() == [False, True]
    assert '"suspicious_rows": 1' in capsys.readouterr().out


def test_training_artifact_contains_reproducible_metadata(labeled_flows):
    artifact, metrics = train_model(labeled_flows)

    metadata = artifact["metadata"]
    assert metadata["artifact_version"] == 1
    assert metadata["feature_columns"] == ["duration", "bytes_per_second"]
    assert metadata["training_rows"] + metadata["test_rows"] == len(labeled_flows)
    assert metadata["holdout_metrics"]["accuracy"] == metrics["accuracy"]
    assert metadata["holdout_metrics"]["macro_f1"] == metrics["macro_f1"]


def test_separate_holdout_evaluation(labeled_flows):
    artifact, _ = train_model(labeled_flows)
    holdout = labeled_flows.iloc[[0, -1]]

    metrics = evaluate_frame(artifact, holdout)

    assert metrics["test_rows"] == 2
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_cli_evaluates_saved_model(tmp_path, labeled_flows, capsys):
    model_file = tmp_path / "model.joblib"
    holdout_file = tmp_path / "holdout.csv"
    labeled_flows.iloc[[0, -1]].to_csv(holdout_file, index=False)

    artifact, _ = train_model(labeled_flows)
    joblib.dump(artifact, model_file)

    assert main(
        [
            "evaluate",
            "--input",
            str(holdout_file),
            "--model",
            str(model_file),
        ]
    ) == 0
    assert '"test_rows": 2' in capsys.readouterr().out
