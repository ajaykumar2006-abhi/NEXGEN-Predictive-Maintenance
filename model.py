"""Predictive-maintenance modelling and artifacts for NEXGEN.

The AI4I benchmark has no genuine timestamp, so the supervised evaluation uses a
fixed stratified 60/20/20 holdout with target- and identifier-derived fields
excluded from the feature set. The training-fitted preprocessor is used for every
inference. Random Forest and XGBoost are compared on validation PR-AUC; the test
partition is evaluated once. An Isolation Forest adds an unsupervised anomaly
signal used only in the health score.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from utils import (
    DEFAULT_MODEL_PATH,
    METADATA_PATH,
    MODEL_FEATURES,
    TARGET,
    IndustrialDataError,
    add_engineered_features,
    classification_metrics,
    validate_equipment_data,
)

SEED = 42


class EquipmentPreprocessor:
    """Median imputation + deterministic engineering features."""

    def __init__(self) -> None:
        self.feature_columns = MODEL_FEATURES
        self.medians: pd.Series | None = None
        self.reference_row: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> EquipmentPreprocessor:
        if df.empty:
            raise IndustrialDataError("Cannot fit the equipment preprocessor on an empty training set.")
        engineered = add_engineered_features(df)
        self.medians = engineered[MODEL_FEATURES].median(numeric_only=True).fillna(0.0)
        transformed = self.transform(df)
        self.reference_row = np.median(transformed, axis=0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.medians is None:
            raise IndustrialDataError("The equipment preprocessor has not been fitted.")
        engineered = add_engineered_features(df)
        missing = [c for c in MODEL_FEATURES if c not in engineered.columns]
        if missing:
            raise IndustrialDataError("Missing engineered sensor fields: " + ", ".join(missing))
        frame = engineered[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
        frame = frame.fillna(self.medians)
        matrix = frame.to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise IndustrialDataError("The sensor record contains values that cannot be processed.")
        return matrix


def _rf(scale_pos_weight: float) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=320,
        max_depth=9,
        min_samples_leaf=3,
        min_samples_split=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=4,
        random_state=SEED,
    )


def _xgb(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=320,
        max_depth=4,
        learning_rate=0.045,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=4,
        random_state=SEED,
    )


def _best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, dict]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, classification_metrics(y_true, probabilities, 0.5)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    threshold = float(thresholds[int(np.argmax(f1))])
    return threshold, classification_metrics(y_true, probabilities, threshold)


def train_maintenance_models(data_path: Path | str) -> dict[str, Any]:
    raw = pd.read_csv(data_path)
    df, report = validate_equipment_data(raw, require_label=True)
    train_val, test = train_test_split(
        df,
        test_size=0.20,
        random_state=SEED,
        stratify=df[TARGET],
    )
    train, validation = train_test_split(
        train_val,
        test_size=0.25,
        random_state=SEED,
        stratify=train_val[TARGET],
    )
    preprocessor = EquipmentPreprocessor()
    preprocessor.fit(train)
    x_train = preprocessor.transform(train)
    x_val = preprocessor.transform(validation)
    x_test = preprocessor.transform(test)
    y_train = train[TARGET].to_numpy()
    y_val = validation[TARGET].to_numpy()
    y_test = test[TARGET].to_numpy()

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    rf = _rf(scale_pos_weight)
    rf.fit(x_train, y_train)
    xgb = _xgb(scale_pos_weight)
    xgb.fit(x_train, y_train)
    rf_raw_val = rf.predict_proba(x_val)[:, 1]
    xgb_raw_val = xgb.predict_proba(x_val)[:, 1]

    raw_pr_auc = {
        "Random Forest": classification_metrics(y_val, rf_raw_val, 0.5)["pr_auc"],
        "XGBoost": classification_metrics(y_val, xgb_raw_val, 0.5)["pr_auc"],
    }
    selected_name = max(raw_pr_auc, key=raw_pr_auc.get)

    def fit_calibrator(scores: np.ndarray) -> LogisticRegression:
        calibrator = LogisticRegression(solver="lbfgs", max_iter=1_000, random_state=SEED)
        calibrator.fit(np.asarray(scores).reshape(-1, 1), y_val)
        return calibrator

    rf_calibrator = fit_calibrator(rf_raw_val)
    xgb_calibrator = fit_calibrator(xgb_raw_val)
    rf_val_scores = rf_calibrator.predict_proba(rf_raw_val.reshape(-1, 1))[:, 1]
    xgb_val_scores = xgb_calibrator.predict_proba(xgb_raw_val.reshape(-1, 1))[:, 1]
    rf_threshold, rf_val_metrics = _best_threshold(y_val, rf_val_scores)
    xgb_threshold, xgb_val_metrics = _best_threshold(y_val, xgb_val_scores)
    selected_threshold = xgb_threshold if selected_name == "XGBoost" else rf_threshold
    selected_calibrator = xgb_calibrator if selected_name == "XGBoost" else rf_calibrator
    final_model = xgb if selected_name == "XGBoost" else rf

    rf_test_scores = rf_calibrator.predict_proba(rf.predict_proba(x_test)[:, 1].reshape(-1, 1))[:, 1]
    xgb_test_scores = xgb_calibrator.predict_proba(xgb.predict_proba(x_test)[:, 1].reshape(-1, 1))[:, 1]
    selected_test_scores = xgb_test_scores if selected_name == "XGBoost" else rf_test_scores
    test_metrics = classification_metrics(y_test, selected_test_scores, selected_threshold)
    validation_metrics = classification_metrics(
        y_val, xgb_val_scores if selected_name == "XGBoost" else rf_val_scores, selected_threshold
    )

    isolation = IsolationForest(
        n_estimators=220,
        contamination=0.03,
        max_samples=min(256, len(x_train)),
        random_state=SEED,
        n_jobs=4,
    )
    isolation.fit(x_train[y_train == 0])
    anomaly_train = -isolation.score_samples(x_train[y_train == 0])
    anomaly_low, anomaly_high = np.percentile(anomaly_train, [1, 99])

    if hasattr(final_model, "feature_importances_"):
        importances = final_model.feature_importances_
        importance_method = "Gini feature importance"
    else:
        importances = np.zeros(len(MODEL_FEATURES))
        importance_method = "Not available"
    feature_importance = (
        pd.DataFrame({"Feature": MODEL_FEATURES, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    comparison = {
        "Random Forest": {
            "validation": rf_val_metrics,
            "validation_threshold": rf_threshold,
            "test_at_selected_threshold": classification_metrics(y_test, rf_test_scores, selected_threshold),
            "test_pr_auc": classification_metrics(y_test, rf_test_scores, 0.5)["pr_auc"],
            "raw_validation_pr_auc": raw_pr_auc["Random Forest"],
        },
        "XGBoost": {
            "validation": xgb_val_metrics,
            "validation_threshold": xgb_threshold,
            "test_at_selected_threshold": classification_metrics(y_test, xgb_test_scores, selected_threshold),
            "test_pr_auc": classification_metrics(y_test, xgb_test_scores, 0.5)["pr_auc"],
            "raw_validation_pr_auc": raw_pr_auc["XGBoost"],
        },
    }
    artifact: dict[str, Any] = {
        "model": final_model,
        "model_name": selected_name,
        "preprocessor": preprocessor,
        "calibrator": selected_calibrator,
        "calibration": "Platt scaling fitted on the validation partition",
        "threshold": float(selected_threshold),
        "metrics": test_metrics,
        "validation_metrics": validation_metrics,
        "comparison": comparison,
        "anomaly_model": isolation,
        "anomaly_bounds": (float(anomaly_low), float(anomaly_high)),
        "feature_importance": feature_importance,
        "importance_method": importance_method,
        "seed": SEED,
        "split": {
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "train_failures": int(train[TARGET].sum()),
            "validation_failures": int(validation[TARGET].sum()),
            "test_failures": int(test[TARGET].sum()),
            "test_udi": test["udi"].astype(int).tolist(),
            "method": "stratified holdout; no genuine timestamp in AI4I 2020",
        },
        "report": report,
        "evaluation": {
            "y_test": y_test,
            "selected_test_scores": selected_test_scores,
            "rf_test_scores": rf_test_scores,
            "xgb_test_scores": xgb_test_scores,
            "y_validation": y_val,
            "rf_validation_scores": rf_val_scores,
            "xgb_validation_scores": xgb_val_scores,
        },
    }
    return artifact


def save_artifact(artifact: dict[str, Any], path: Path | str = DEFAULT_MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(artifact, fh, protocol=pickle.HIGHEST_PROTOCOL)
    metadata = {
        "model_name": artifact["model_name"],
        "threshold": artifact["threshold"],
        "calibration": artifact["calibration"],
        "metrics": artifact["metrics"],
        "validation_metrics": artifact["validation_metrics"],
        "comparison": artifact["comparison"],
        # Keep the per-record test UDI list in the binary artifact (needed for the
        # held-out view) but out of the human-readable metadata.
        "split": {k: v for k, v in artifact["split"].items() if k != "test_udi"},
        "dataset": artifact["report"],
        "seed": artifact["seed"],
        "features": MODEL_FEATURES,
        "anomaly_bounds": artifact["anomaly_bounds"],
        "validation_design": "Stratified 60/20/20 holdout; no timestamps exist in AI4I 2020.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_artifact(path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise IndustrialDataError(
            "The trained maintenance model is missing. Run python model.py to rebuild models/maintenance_model.pkl."
        )
    try:
        with path.open("rb") as fh:
            artifact = pickle.load(fh)
    except Exception as exc:
        raise IndustrialDataError("The maintenance model artifact could not be loaded or is incompatible.") from exc
    required = {"model", "preprocessor", "calibrator", "threshold", "metrics", "anomaly_model"}
    if not required.issubset(artifact):
        raise IndustrialDataError("The maintenance model artifact is incomplete.")
    return artifact


def load_metadata(path: Path | str = METADATA_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


if __name__ == "__main__":
    import model as model_module

    artifact = model_module.train_maintenance_models(
        Path(__file__).parent / "data" / "ai4i2020.csv"
    )
    model_module.save_artifact(artifact)
    print(json.dumps({"model": artifact["model_name"], **artifact["metrics"]}, indent=2))
