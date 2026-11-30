from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEP = "|"
ENCODING = "cp1251"
DATE_FORMAT = "%d.%m.%Y %H:%M"
TARGET = "rent_rub"
RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "rent_v23.csv"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def read_raw(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=SEP, encoding=ENCODING, dtype=str)


def parse_target(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _raw_lines(path: str | Path) -> list[str]:
    return Path(path).read_text(encoding=ENCODING).splitlines()


def save_raw_test(path: str | Path, raw_path: str | Path, test_index: pd.Index) -> Path:
    path = Path(path)
    lines = _raw_lines(raw_path)
    selected = [lines[0]] + [lines[i + 1] for i in test_index]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(selected) + "\n", encoding=ENCODING)
    return path
