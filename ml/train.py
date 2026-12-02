"""Steps 4-6 - train both models, run the research analysis and save artifacts.

Run from the project root:  python -m ml.train
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ml.config import (
    DEFAULT_THRESHOLD, DT_MAX_DEPTH, DT_MIN_SAMPLES_LEAF, DT_MODEL_PATH, LR_MAX_ITER, LR_MODEL_PATH,
    METRICS_PATH, MODELS_DIR, PREPROCESSOR_PATH, RANDOM_STATE, RISK_LOW_MIN, RISK_MEDIUM_MIN, TARGET,
    TEST_CSV, THRESHOLDS, TRAIN_CSV, VALIDATION_SIZE,
)
from ml.preprocess import Preprocessor, clean, encode_target, inspect, load_dataset


# ------------------------------------------------------------------ metrics
def evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "predicted_positive_rate": round(float(y_pred.mean()), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def threshold_analysis(y_true: np.ndarray, y_prob: np.ndarray) -> list[dict]:
    """Logistic Regression performance at each threshold 0.30-0.70."""
    rows = []
    for t in THRESHOLDS:
        m = evaluate(y_true, y_prob, t)
        rows.append({k: m[k] for k in ("threshold", "accuracy", "precision", "recall", "f1",
                                         "predicted_positive_rate")})
    return rows


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Threshold with the best F1 on validation data (ties -> closest to 0.50)."""
    scores = [(f1_score(y_true, (y_prob >= t).astype(int), zero_division=0), -abs(t - 0.5), t)
              for t in THRESHOLDS]
    return max(scores)[2]


def disagreement_analysis(y_true: np.ndarray, lr_pred: np.ndarray, dt_pred: np.ndarray) -> dict:
    disagree = lr_pred != dt_pred
    lr_ok, dt_ok = lr_pred == y_true, dt_pred == y_true
    agree = ~disagree

    def acc(mask, correct):
        return round(float(correct[mask].mean()), 4) if mask.any() else None

    return {
        "total": int(len(y_true)),
        "disagreement_count": int(disagree.sum()),
        "disagreement_rate": round(float(disagree.mean()), 4),
        "outcomes": {
            "both_correct": int((lr_ok & dt_ok).sum()),
            "lr_only_correct": int((lr_ok & ~dt_ok).sum()),
            "dt_only_correct": int((~lr_ok & dt_ok).sum()),
            "both_wrong": int((~lr_ok & ~dt_ok).sum()),
        },
        # Lower accuracy on disagreement cases supports using them as a human-review signal
        "lr_accuracy_when_agree": acc(agree, lr_ok),
        "lr_accuracy_when_disagree": acc(disagree, lr_ok),
    }


# -------------------------------------------------------------------- train
def build_models() -> tuple[LogisticRegression, DecisionTreeClassifier]:
    lr = LogisticRegression(max_iter=LR_MAX_ITER, random_state=RANDOM_STATE)
    dt = DecisionTreeClassifier(max_depth=DT_MAX_DEPTH, min_samples_leaf=DT_MIN_SAMPLES_LEAF,
                                random_state=RANDOM_STATE)
    return lr, dt


def main() -> dict:
    # Step 3: inspect and clean
    train_raw, test_raw = load_dataset(TRAIN_CSV), load_dataset(TEST_CSV)
    inspection = {"train": inspect(train_raw), "test": inspect(test_raw)}
    train_df, train_report = clean(train_raw)
    test_df, test_report = clean(test_raw)
    y_train, y_test = encode_target(train_df[TARGET]), encode_target(test_df[TARGET])

    # Step 4a: pick the LR threshold on a validation split of the training data
    fit_df, val_df, y_fit, y_val = train_test_split(
        train_df, y_train, test_size=VALIDATION_SIZE, stratify=y_train, random_state=RANDOM_STATE)
    prep = Preprocessor().fit(fit_df)
    lr, _ = build_models()
    lr.fit(prep.transform(fit_df), y_fit)
    threshold = select_threshold(y_val, lr.predict_proba(prep.transform(val_df))[:, 1])

    # Step 4b: refit preprocessing and both models on all training data
    prep = Preprocessor().fit(train_df)
    X_train, X_test = prep.transform(train_df), prep.transform(test_df)
    lr, dt = build_models()
    lr.fit(X_train, y_train)
    dt.fit(X_train, y_train)

    # Step 4c: evaluate on held-out test data
    lr_prob, dt_prob = lr.predict_proba(X_test)[:, 1], dt.predict_proba(X_test)[:, 1]
    lr_pred = (lr_prob >= threshold).astype(int)
    dt_pred = (dt_prob >= DEFAULT_THRESHOLD).astype(int)
    majority = int(y_train.mean() >= 0.5)

    # Step 5: research analysis
    thresholds = threshold_analysis(y_test, lr_prob)
    disagreement = disagreement_analysis(y_test, lr_pred, dt_pred)

    # Step 6: save artifacts
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(lr, LR_MODEL_PATH)
    joblib.dump(dt, DT_MODEL_PATH)
    prep.save(PREPROCESSOR_PATH)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_state": RANDOM_STATE,
        "dataset": {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "validation_share_for_threshold": VALIDATION_SIZE,
            "placed_rate_train": round(float(y_train.mean()), 4),
            "placed_rate_test": round(float(y_test.mean()), 4),
            "inspection": inspection,
            "cleaning": {"train": train_report, "test": test_report},
        },
        "feature_order": prep.feature_order,
        "threshold": {
            "selected": threshold,
            "selection_method": "Highest F1 on a validation split of the training data",
            "range": [THRESHOLDS[0], THRESHOLDS[-1]],
        },
        "risk_bands": {"low_min": RISK_LOW_MIN, "medium_min": RISK_MEDIUM_MIN},
        "baseline": {
            "majority_class": "Placed" if majority else "Not Placed",
            "accuracy": round(float((y_test == majority).mean()), 4),
        },
        "models": {
            "logistic_regression": {
                "params": {"max_iter": LR_MAX_ITER, "C": lr.C, "penalty": "l2"},
                "intercept": round(float(lr.intercept_[0]), 6),
                "coefficients": {f: round(float(c), 6) for f, c in zip(prep.feature_order, lr.coef_[0])},
                "test_metrics": evaluate(y_test, lr_prob, threshold),
            },
            "decision_tree": {
                "params": {"max_depth": DT_MAX_DEPTH, "min_samples_leaf": DT_MIN_SAMPLES_LEAF},
                "depth": int(dt.get_depth()),
                "leaves": int(dt.get_n_leaves()),
                "feature_importance": {f: round(float(v), 4)
                                       for f, v in zip(prep.feature_order, dt.feature_importances_)},
                "test_metrics": evaluate(y_test, dt_prob, DEFAULT_THRESHOLD),
            },
        },
        "threshold_analysis": thresholds,
        "disagreement": disagreement,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _print_summary(metrics)
    return metrics


def _print_summary(m: dict) -> None:
    lr_m = m["models"]["logistic_regression"]["test_metrics"]
    dt_m = m["models"]["decision_tree"]["test_metrics"]
    print(f"Train rows: {m['dataset']['train_rows']}  Test rows: {m['dataset']['test_rows']}")
    print(f"Selected LR threshold: {m['threshold']['selected']}")
    print(f"Baseline accuracy ({m['baseline']['majority_class']}): {m['baseline']['accuracy']}")
    print(f"{'Model':<22}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}{'AUC':>8}")
    for name, s in (("Logistic Regression", lr_m), ("Decision Tree", dt_m)):
        print(f"{name:<22}{s['accuracy']:>8}{s['precision']:>8}{s['recall']:>8}{s['f1']:>8}{s['roc_auc']:>8}")
    print("\nThreshold  Acc     Prec    Rec     F1      Pos-rate")
    for r in m["threshold_analysis"]:
        print(f"{r['threshold']:<10}{r['accuracy']:<8}{r['precision']:<8}{r['recall']:<8}{r['f1']:<8}"
              f"{r['predicted_positive_rate']}")
    d = m["disagreement"]
    print(f"\nDisagreement: {d['disagreement_count']}/{d['total']} ({d['disagreement_rate']:.2%})")
    print(f"Outcomes: {d['outcomes']}")
    print(f"LR accuracy when models agree: {d['lr_accuracy_when_agree']}, "
          f"disagree: {d['lr_accuracy_when_disagree']}")
    print(f"\nSaved artifacts to {METRICS_PATH.parent}")


if __name__ == "__main__":
    main()
