# AI-Based Cybersecurity Threat Detection

An academic machine-learning prototype that analyses labelled network-traffic CSV records and compares a Decision Tree with a Random Forest. The system identifies benign and suspicious activity and reports accuracy, precision, recall, F1-score, and a confusion matrix.

This prototype supports investigation and prioritisation; it does not block traffic or provide guaranteed real-time production protection.

## Features

- CSV upload in a Streamlit interface
- Built-in demo dataset
- Automatic numeric and categorical feature preparation
- Decision Tree and Random Forest comparison
- Confusion matrices and classification metrics
- Optional saving of the best model
- Command-line training script

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the web interface

```powershell
streamlit run app.py
```

Upload a labelled CSV, select the target column, and train the models.

A 1,000-row synthetic dataset is included at `data/raw/network_traffic.csv`. It contains numeric and categorical network features plus a `label` column (`Benign` or `Suspicious`).

The CSV must contain:

- one target/label column
- at least 10 data rows
- at least two target classes
- network features in numeric or text columns

For a binary label, the model treats the last value in sorted label order as positive when calculating binary precision and recall.

## Train from the command line

```powershell
python train.py data/raw/network_traffic.csv label
```

The model is saved to `models/best_model.joblib` by default.

## Run tests

```powershell
python -m pip install pytest
python -m pytest tests
```
