import argparse
from pathlib import Path

import pandas as pd

from src.training import save_model, train_and_compare


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare threat-detection classifiers."
    )
    parser.add_argument("csv", help="Path to a labelled network-traffic CSV")
    parser.add_argument("target", help="Name of the target/label column")
    parser.add_argument(
        "--model",
        default="models/best_model.joblib",
        help="Destination for the selected model",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    results, trained_models, _ = train_and_compare(data, args.target)
    best_name = max(results, key=lambda name: results[name]["f1"])
    save_model(trained_models[best_name], args.model)

    print(f"Best model: {best_name}")
    for name, metrics in results.items():
        print(
            f"{name}: accuracy={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, f1={metrics['f1']:.4f}"
        )
    print(f"Saved model to: {Path(args.model)}")


if __name__ == "__main__":
    main()
