"""Step 3 - dataset inspection, cleaning, encoding and scaling."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import (
    BINARY_FEATURES, DEGREE_FEATURE, DEGREE_TYPES, NEGATIVE_LABEL, NUMERIC_FEATURES,
    POSITIVE_LABEL, RAW_FEATURES, TARGET, VALID_RANGES,
)

YES_NO = {"yes": "Yes", "no": "No", "y": "Yes", "n": "No", "1": "Yes", "0": "No"}
DEGREE_LOOKUP = {d.lower(): d for d in DEGREE_TYPES}
TARGET_LOOKUP = {POSITIVE_LABEL.lower(): POSITIVE_LABEL, NEGATIVE_LABEL.lower(): NEGATIVE_LABEL}


# ------------------------------------------------------------------ loading
def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read a CSV and make sure every required column is present."""
    df = pd.read_csv(path)
    missing = [c for c in RAW_FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df[RAW_FEATURES + [TARGET]]


# --------------------------------------------------------------- inspection
def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce types and canonical spellings. Unknown values become NaN."""
    df = df.copy()
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[DEGREE_FEATURE] = df[DEGREE_FEATURE].astype(str).str.strip().str.lower().map(DEGREE_LOOKUP)
    for col in BINARY_FEATURES:
        df[col] = df[col].astype(str).str.strip().str.lower().map(YES_NO)
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].astype(str).str.strip().str.lower().map(TARGET_LOOKUP)
    return df


def invalid_mask(df: pd.DataFrame) -> pd.DataFrame:
    """True where a present value is the wrong type, out of range or not an allowed category."""
    norm = _normalise(df)
    mask = pd.DataFrame(False, index=df.index, columns=norm.columns)
    for col in norm.columns:
        present = df[col].notna()
        mask[col] = present & norm[col].isna()
    for col, (lo, hi) in VALID_RANGES.items():
        mask[col] |= norm[col].notna() & ~norm[col].between(lo, hi)
    return mask


def inspect(df: pd.DataFrame) -> dict:
    """Summary of shape, missing, duplicate and invalid values, and class balance."""
    missing = df.isna().sum()
    invalid = invalid_mask(df).sum()
    target = _normalise(df)[TARGET]
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing": {c: int(n) for c, n in missing.items() if n},
        "duplicates": int(df.duplicated().sum()),
        "invalid": {c: int(n) for c, n in invalid.items() if n},
        "placed_rate": round(float((target == POSITIVE_LABEL).mean()), 4),
    }


# ----------------------------------------------------------------- cleaning
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Normalise values, turn invalid feature values into NaN (imputed later),
    drop rows without a valid target and drop duplicate rows."""
    bad = invalid_mask(df)
    out = _normalise(df)
    for col, (lo, hi) in VALID_RANGES.items():
        out.loc[~out[col].between(lo, hi), col] = np.nan

    rows_in = len(out)
    out = out[out[TARGET].notna()]
    bad_target = rows_in - len(out)
    before_dups = len(out)
    out = out.drop_duplicates().reset_index(drop=True)

    report = {
        "rows_in": rows_in,
        "dropped_invalid_target": int(bad_target),
        "dropped_duplicates": int(before_dups - len(out)),
        "invalid_values_set_missing": int(bad[RAW_FEATURES].values.sum()),
        "missing_after_cleaning": int(out[RAW_FEATURES].isna().values.sum()),
        "rows_out": int(len(out)),
    }
    return out, report


def encode_target(series: pd.Series) -> np.ndarray:
    return (series == POSITIVE_LABEL).astype(int).to_numpy()


# ------------------------------------------------------------- preprocessor
class Preprocessor:
    """Impute, encode and standardise features. Fitted on training data only,
    saved as JSON and reused unchanged at prediction time."""

    def __init__(self) -> None:
        self.medians: dict[str, float] = {}
        self.modes: dict[str, str] = {}
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}

    @property
    def feature_order(self) -> list[str]:
        return (NUMERIC_FEATURES
                + [f"{DEGREE_FEATURE}_{d}" for d in DEGREE_TYPES]
                + BINARY_FEATURES)

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        df = _normalise(df)
        self.medians = {c: float(df[c].median()) for c in NUMERIC_FEATURES}
        self.modes = {c: str(df[c].mode().iloc[0]) for c in [DEGREE_FEATURE] + BINARY_FEATURES}
        filled = df[NUMERIC_FEATURES].fillna(self.medians)
        self.means = {c: float(filled[c].mean()) for c in NUMERIC_FEATURES}
        self.stds = {c: float(filled[c].std(ddof=0)) or 1.0 for c in NUMERIC_FEATURES}
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.means:
            raise RuntimeError("Preprocessor is not fitted")
        df = _normalise(df)
        num = df[NUMERIC_FEATURES].fillna(self.medians)
        num = (num - pd.Series(self.means)) / pd.Series(self.stds)

        degree = df[DEGREE_FEATURE].fillna(self.modes[DEGREE_FEATURE])
        onehot = pd.DataFrame({f"{DEGREE_FEATURE}_{d}": (degree == d).astype(float) for d in DEGREE_TYPES},
                              index=df.index)
        binary = pd.DataFrame({c: (df[c].fillna(self.modes[c]) == "Yes").astype(float) for c in BINARY_FEATURES},
                              index=df.index)
        X = pd.concat([num, onehot, binary], axis=1)[self.feature_order]
        return X.to_numpy(dtype=float)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    # ---- persistence
    def to_dict(self) -> dict:
        return {"feature_order": self.feature_order, "medians": self.medians,
                "modes": self.modes, "means": self.means, "stds": self.stds}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls()
        obj.medians, obj.modes = data["medians"], data["modes"]
        obj.means, obj.stds = data["means"], data["stds"]
        if data["feature_order"] != obj.feature_order:
            raise ValueError("Saved feature order does not match the current code")
        return obj
