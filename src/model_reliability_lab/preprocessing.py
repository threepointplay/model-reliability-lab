"""Fit feature transformations inside each model pipeline."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from model_reliability_lab.data import SAFE_CATEGORICAL, SAFE_NUMERIC


def _previous_contact_days(frame: pd.DataFrame) -> pd.DataFrame:
    days = frame["pdays"]
    return pd.DataFrame({"pdays": days.mask(days.eq(999), np.nan)}, index=frame.index)


def build_preprocessor(*, include_duration: bool = False) -> ColumnTransformer:
    numeric = [name for name in SAFE_NUMERIC if name != "pdays"]
    if include_duration:
        numeric.append("duration")
    historical_days = Pipeline(
        [
            (
                "mask_sentinel",
                FunctionTransformer(_previous_contact_days, feature_names_out="one-to-one"),
            ),
            ("fill_days", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale_days", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(SAFE_CATEGORICAL),
            ),
            ("historical_days", historical_days, ["pdays"]),
            (
                "no_previous_contact",
                FunctionTransformer(lambda frame: frame.eq(999), feature_names_out="one-to-one"),
                ["pdays"],
            ),
        ],
        remainder="drop",
    )
