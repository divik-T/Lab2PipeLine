from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from modules.data import MODELS_DIR, TARGET, parse_target, read_raw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict rent for a raw test CSV")
    parser.add_argument(
        "--test_path",
        required=True,
        type=Path,
        help="Путь к сырой тестовой выборке в формате rent_v23.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_path = args.test_path.resolve()
    if not test_path.exists():
        raise FileNotFoundError(f"Тестовый файл не найден: {test_path}")

    model = joblib.load(MODELS_DIR / "best_model.joblib")
    test = read_raw(test_path)

    if TARGET not in test.columns:
        raise ValueError(f"В тестовой выборке нет колонки {TARGET!r}")

    predictions = model.predict(test)
    test_with_predict = test.copy()
    test_with_predict["predict"] = predictions

    stem = test_path.with_suffix("")
    predicts_path = test_path.with_name(f"{stem.name}_predicts.csv")
    metrics_path = test_path.with_name(f"{stem.name}_metrics.txt")

    test_with_predict.to_csv(
        predicts_path, sep="|", index=False, encoding="cp1251"
    )

    y_true = parse_target(test[TARGET])
    metrics = {
        "R2": r2_score(y_true, predictions),
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
    }
    metrics_line = (
        f"R2={metrics['R2']:.6f}|"
        f"MAE={metrics['MAE']:.6f}|"
        f"RMSE={metrics['RMSE']:.6f}"
    )
    metrics_path.write_text(metrics_line + "\n", encoding="utf-8")

    print(f"Predictions: {predicts_path}")
    print(f"Metrics:     {metrics_path}")
    print(metrics_line)


if __name__ == "__main__":
    main()
