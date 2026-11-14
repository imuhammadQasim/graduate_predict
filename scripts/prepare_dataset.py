"""Convert raw dataset (data/raw/) into the GraduPredict column format (data/).

Run: python scripts/prepare_dataset.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"
SEED = 42

# B.Sc (2-year) was replaced by ADP in Pakistan; B.Tech/BCA are 4-year BS; MCA is Masters
DEGREE_MAP = {"B.Sc": "ADP", "B.Tech": "BS", "BCA": "BS", "MCA": "Masters"}

COLUMNS = [
    "matric_percentage",
    "intermediate_percentage",
    "degree_type",
    "degree_percentage",
    "employability_test_score",
    "internships",
    "projects",
    "communication_rating",
    "technical_rating",
    "backlogs",
    "work_experience",
    "employability_training",
    "placement_status",
]


def convert(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    degree_pct = (df["CGPA"] * 10).clip(0, 100)

    # Not in raw data: synthesised, correlated with degree performance
    matric = (30 + 0.6 * degree_pct + rng.normal(0, 6, n)).clip(33, 99)
    inter = (0.5 * matric + 0.3 * degree_pct + 12 + rng.normal(0, 5, n)).clip(33, 99)

    # Not in raw data: work experience more likely with more internships
    p_work = 0.15 + 0.10 * df["Internships"]
    work_exp = np.where(rng.random(n) < p_work, "Yes", "No")

    out = pd.DataFrame({
        "matric_percentage": matric.round(2),
        "intermediate_percentage": inter.round(2),
        "degree_type": df["Degree"].map(DEGREE_MAP),
        "degree_percentage": degree_pct.round(2),
        "employability_test_score": df["Aptitude_Test_Score"],
        "internships": df["Internships"],
        "projects": df["Projects"],
        "communication_rating": df["Communication_Skills"],
        "technical_rating": df["Coding_Skills"],
        "backlogs": df["Backlogs"],
        "work_experience": work_exp,
        "employability_training": np.where(df["Certifications"] >= 2, "Yes", "No"),
        "placement_status": df["Placement_Status"],
    })
    return out[COLUMNS]


def main() -> None:
    rng = np.random.default_rng(SEED)
    for name in ("train", "test"):
        raw = pd.read_csv(RAW / f"{name}.csv")
        out = convert(raw, rng)
        assert out["degree_type"].notna().all(), "Unknown degree in raw data"
        path = OUT / f"placement_{name}.csv"
        out.to_csv(path, index=False)
        print(f"{path.name}: {out.shape}, placed rate = "
              f"{(out.placement_status == 'Placed').mean():.2%}")


if __name__ == "__main__":
    main()
