# AI-Based Cybersecurity Threat Detection

A small, defensive machine-learning project that trains a classifier on labeled
network-flow records and scores new records from CSV. It does not capture traffic,
scan hosts, or take automated action on a network.

## Requirements

- Python 3.10+
- Labeled flow data with at least two classes and numeric feature columns

Install the package and test dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

## Train

The training CSV must include a `label` column by default. Numeric columns other
than the label are used as model features; string columns are ignored. Exclude
identifiers, IP addresses, timestamps, and other fields that could cause data
leakage before training.

```bash
threat-detector train \
  --input flows.csv \
  --label-column label \
  --model artifacts/threat-detector.joblib
```

The command reports holdout accuracy, macro F1, and per-class metrics. The
holdout split is stratified and reproducible. Every class needs at least two
rows. A model file is written to the specified path.

The saved artifact includes metadata for its feature schema, classes, training
size, holdout size, and validation metrics. This information helps prevent an
incompatible or unreproducible model from being used accidentally.

## Classify

The prediction CSV must contain the same numeric feature columns used for
training. Extra columns are ignored. Missing, non-numeric, or infinite feature
values are rejected rather than silently imputed.

```bash
threat-detector predict \
  --input new-flows.csv \
  --model artifacts/threat-detector.joblib \
  --output predictions.csv
```

The output contains the predicted label, the model's maximum class probability
(`confidence`), and `is_suspicious`. Labels named `BENIGN`, `NORMAL`, or `0`
(case-insensitive) are treated as benign; other labels are flagged. Review the
label convention of your dataset before using this field.

## Evaluate on a separate holdout

For a stronger test than the random holdout created during training, evaluate
the saved model on data from a separate time period or network segment:

```bash
threat-detector evaluate \
  --input heldout-flows.csv \
  --model artifacts/threat-detector.joblib
```

The held-out CSV must contain the training label column and all required numeric
features. The command reports accuracy, macro F1, per-class metrics, row count,
and class counts. It does not create or modify a model.

## Data format and safe use

Use authorized, privacy-reviewed flow metadata from a dataset such as a
carefully prepared CICFlowMeter export. Do not include packet payloads or
unnecessary personal data. For example:

```csv
flow_duration,total_fwd_packets,total_backward_packets,label
0.12,8,7,BENIGN
4.90,1,0,PORT_SCAN
```

Predictions are advisory and depend on the quality and representativeness of
the training data. Validate the model on data from a separate time period or
network segment before operational use; this baseline is not a substitute for
monitoring, incident response, or other security controls. Only load model
artifacts from trusted sources because joblib files can execute code when
loaded.

## Tests

```bash
pytest
```
