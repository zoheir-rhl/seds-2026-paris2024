"""Shared feature engineering for training and the Gradio application.

All features are known BEFORE the competition (entry-list information):
gender, NOC, primary sport, age, height (plus a missing-height flag),
and the size / sport breadth of the country delegation.

Target-derived files (medals.csv / medallists.csv) are NEVER used as
features; they only define the target for training and the dashboard views.
"""
from __future__ import annotations

import ast
from datetime import datetime

import numpy as np
import pandas as pd

REFERENCE_DATE = pd.Timestamp("2024-07-26")  # Paris 2024 opening ceremony

CATEGORICAL_FEATURES = ["gender", "country_code", "sport"]
NUMERIC_FEATURES = [
    "age",
    "height",
    "height_missing",
    "delegation_size",
    "delegation_num_sports",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def parse_list(value) -> list[str]:
    """Parse list-like strings stored in the Kaggle CSV files."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            return [str(x) for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    # A few Kaggle rows use unquoted brackets such as "[Athletics]".
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if inner:
            return [
                part.strip().strip("'\"")
                for part in inner.split(",")
                if part.strip().strip("'\"")
            ]
    return [text]


def _age_from_birth_date(series: pd.Series) -> pd.Series:
    dates = pd.to_datetime(series, errors="coerce")
    return ((REFERENCE_DATE - dates).dt.days / 365.25).round(1)


def country_statistics(athletes: pd.DataFrame) -> pd.DataFrame:
    """Pre-competition delegation stats computed from the entry roster only."""
    roster = athletes[["country_code", "disciplines"]].copy()
    roster["_sport"] = roster["disciplines"].apply(
        lambda v: (parse_list(v) or ["Unknown"])[0]
    )
    agg = roster.groupby("country_code").agg(
        delegation_size=("country_code", "size"),
        delegation_num_sports=("_sport", "nunique"),
    )
    return agg.reset_index()


def build_athlete_features(
    athletes: pd.DataFrame,
    medallists: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return one row per athlete with model features (+ target if medallists given)."""
    df = athletes.copy()
    df["sport"] = df["disciplines"].apply(lambda v: (parse_list(v) or ["Unknown"])[0])
    df["age"] = _age_from_birth_date(df["birth_date"])

    height = pd.to_numeric(df["height"], errors="coerce")
    height = height.where(height > 0)  # 0 means missing in the Kaggle dataset
    df["height"] = height
    df["height_missing"] = height.isna().astype(int)

    weight = pd.to_numeric(df["weight"], errors="coerce")
    df["weight_clean"] = weight.where(weight > 0)

    stats = country_statistics(athletes)
    df = df.merge(stats, on="country_code", how="left")
    df["delegation_size"] = df["delegation_size"].fillna(1).astype(int)
    df["delegation_num_sports"] = df["delegation_num_sports"].fillna(1).astype(int)

    if medallists is not None:
        medal_codes = set(
            pd.to_numeric(medallists["code_athlete"], errors="coerce")
            .dropna()
            .astype(int)
        )
        df["medal_winner"] = df["code"].astype(int).isin(medal_codes).astype(int)
    return df


def athlete_label(row: pd.Series) -> str:
    return f"{row['name']} ({row['code']}) — {row['country_code']} — {row['sport']}"
