from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from modules.transformers import RentCleaner

NUM_COLS = [
    "total_area",
    "ceiling_height",
    "distance_to_center_km",
    "rooms",
    "year_built",
    "metro_distance_m",
    "floor_ratio",
]

BOOL_COLS = [
    "elevator",
    "appliances",
    "parking_grounded",
    "is_studio",
    "floor_err",
    "area_err",
]

ORD_COLS = ["renovation", "furniture"]
CAT_COLS = ["district", "house_type"]

RENOVATION_ORDER = [
    "без ремонта",
    "косметический",
    "евроремонт",
    "дизайнерский",
]
FURNITURE_ORDER = ["нет", "частично", "полностью"]


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    ordinal_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[RENOVATION_ORDER, FURNITURE_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, NUM_COLS),
            ("bool", "passthrough", BOOL_COLS),
            ("ord", ordinal_pipe, ORD_COLS),
            ("cat", categorical_pipe, CAT_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model(estimator) -> TransformedTargetRegressor:

    return TransformedTargetRegressor(
        regressor=Pipeline(
            [
                ("clean", RentCleaner()),
                ("prep", build_preprocessor()),
                ("model", estimator),
            ]
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )
