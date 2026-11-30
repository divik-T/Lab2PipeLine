from __future__ import annotations

import difflib

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DISTRICTS = [
    "Советский",
    "Кировский",
    "Ленинский",
    "Первомайский",
    "Заречный",
    "Северный",
    "Октябрьский",
    "Железнодорожный",
    "Лесной",
    "Промышленный",
    "Центральный",
    "Южный",
]

DISTRICT_ALIASES = {
    "ж/д": "Железнодорожный",
    "ж/д район": "Железнодорожный",
    "центр.": "Центральный",
    "пром.": "Промышленный",
    "зареченский": "Заречный",
    "кировскии": "Кировский",
    "ленинскийй": "Ленинский",
    "перво-майский": "Первомайский",
    "лесной мкр.": "Лесной",
}

LATIN_TO_CYRILLIC = str.maketrans(
    "aceopxykmtbhACEO", "асеорхукмтвнАСЕО"
)

NUMERIC_COLUMNS = [
    "total_area",
    "ceiling_height",
    "distance_to_center_km",
    "rooms",
    "year_built",
    "metro_distance_m",
    "floor",
    "floors_total",
    "living_area",
    "kitchen_area",
]

BOOLEAN_COLUMNS = ["elevator", "appliances"]

CATEGORICAL_COLUMNS = [
    "district",
    "house_type",
    "renovation",
    "furniture",
    "parking",
]


def normalize_district(value) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA
    text = " ".join(
        str(value)
        .replace("ё", "е")
        .replace("Ё", "Е")
        .translate(LATIN_TO_CYRILLIC)
        .lower()
        .split()
    )
    for suffix in (" р-н", " район", " мкр.", " мкр"):
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
    if text in DISTRICT_ALIASES:
        return DISTRICT_ALIASES[text]
    candidate = text.capitalize()
    if candidate in DISTRICTS:
        return candidate
    close = difflib.get_close_matches(candidate, DISTRICTS, n=1, cutoff=0.75)
    return close[0] if close else candidate


def _to_number(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _to_binary(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype("float64")
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"да": 1.0, "нет": 0.0, "true": 1.0, "false": 0.0})
        .astype("float64")
    )


def _to_object_string(series: pd.Series) -> pd.Series:
    result = series.astype("string").astype(object)
    return result.where(pd.notna(result), np.nan)


class RentCleaner(BaseEstimator, TransformerMixin):

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        for column in NUMERIC_COLUMNS:
            if column in X.columns:
                X[column] = _to_number(X[column])

        for column in BOOLEAN_COLUMNS:
            if column in X.columns:
                X[column] = _to_binary(X[column])

        if "district" in X.columns:
            X["district"] = _to_object_string(
                X["district"].map(normalize_district)
            )

        for column in CATEGORICAL_COLUMNS:
            if column in X.columns:
                X[column] = _to_object_string(X[column])

        X.loc[X["total_area"] > 200, "total_area"] /= 10.0
        X.loc[X["ceiling_height"] > 10, "ceiling_height"] /= 100.0

        X.loc[X["year_built"].eq(1900), "year_built"] = np.nan

        floor_error = X["floor"] > X["floors_total"]
        area_error = (
            X["living_area"] + X["kitchen_area"]
        ) > X["total_area"]
        studio = X["rooms"].eq(0) & X["kitchen_area"].isna()

        X["floor_ratio"] = X["floor"] / X["floors_total"]
        X["parking_grounded"] = (
            X["parking"].astype("string").str.strip().eq("подземная")
        )
        X["is_studio"] = studio
        X["floor_err"] = floor_error
        X["area_err"] = area_error

        for column in [
            "elevator",
            "appliances",
            "parking_grounded",
            "is_studio",
            "floor_err",
            "area_err",
        ]:
            if column in X.columns:
                X[column] = X[column].fillna(False).astype("float64")

        for column in [
            "total_area",
            "ceiling_height",
            "distance_to_center_km",
            "rooms",
            "year_built",
            "metro_distance_m",
            "floor_ratio",
        ]:
            if column in X.columns:
                X[column] = X[column].astype("float64")

        return X
