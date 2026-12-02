"""Shared constants for training and prediction."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

TRAIN_CSV = DATA_DIR / "placement_train.csv"
TEST_CSV = DATA_DIR / "placement_test.csv"

LR_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
DT_MODEL_PATH = MODELS_DIR / "decision_tree.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.2  # share of training data used to pick the threshold

# ---- columns
TARGET = "placement_status"
POSITIVE_LABEL = "Placed"
NEGATIVE_LABEL = "Not Placed"

NUMERIC_FEATURES = [
    "matric_percentage",
    "intermediate_percentage",
    "degree_percentage",
    "employability_test_score",
    "internships",
    "projects",
    "communication_rating",
    "technical_rating",
    "backlogs",
]
INTEGER_FEATURES = ["internships", "projects", "communication_rating", "technical_rating", "backlogs"]
DEGREE_FEATURE = "degree_type"
DEGREE_TYPES = ["ADP", "BS", "Masters"]
BINARY_FEATURES = ["work_experience", "employability_training"]  # Yes / No

RAW_FEATURES = NUMERIC_FEATURES + [DEGREE_FEATURE] + BINARY_FEATURES

# Valid input ranges (SRS FR-03), inclusive
VALID_RANGES = {
    "matric_percentage": (0, 100),
    "intermediate_percentage": (0, 100),
    "degree_percentage": (0, 100),
    "employability_test_score": (0, 100),
    "internships": (0, 10),
    "projects": (0, 20),
    "communication_rating": (1, 10),
    "technical_rating": (1, 10),
    "backlogs": (0, 20),
}

# ---- models
DT_MAX_DEPTH = 4          # "shallow" decision tree
DT_MIN_SAMPLES_LEAF = 20
LR_MAX_ITER = 1000

# ---- thresholds and risk
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
DEFAULT_THRESHOLD = 0.50
RISK_LOW_MIN = 0.70     # >= 70%  -> Low risk
RISK_MEDIUM_MIN = 0.45  # 45-70%  -> Medium risk, below -> High risk

LABEL_PLACED = "Likely placed"
LABEL_AT_RISK = "At risk"
