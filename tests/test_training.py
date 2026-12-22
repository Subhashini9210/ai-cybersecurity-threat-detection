import numpy as np
import pandas as pd

from src.training import train_and_compare


def test_train_and_compare_returns_two_models_and_metrics():
    rng = np.random.default_rng(1)
    size = 100
    label = np.array(["Benign", "Suspicious"] * (size // 2))
    data = pd.DataFrame(
        {
            "duration": rng.normal(size=size),
            "protocol": rng.choice(["TCP", "UDP"], size=size),
            "label": label,
        }
    )

    results, models, _ = train_and_compare(data, "label")

    assert set(results) == {"Decision Tree", "Random Forest"}
    assert set(models) == {"Decision Tree", "Random Forest"}
    for metrics in results.values():
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1"] <= 1
