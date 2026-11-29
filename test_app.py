"""Automated tests for NEXGEN sensor validation, scoring, reporting and navigation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from model import EquipmentPreprocessor, load_artifact, load_metadata
from utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_LABELS,
    MODEL_FEATURES,
    IndustrialDataError,
    add_engineered_features,
    add_rolling_features,
    build_pdf_report,
    classification_metrics,
    equipment_csv,
    equipment_recommendations,
    load_default_equipment,
    risk_level,
    score_equipment,
    validate_equipment_data,
)


@pytest.fixture(scope="module")
def equipment() -> tuple[pd.DataFrame, dict]:
    return load_default_equipment()


@pytest.fixture(scope="module")
def artifact() -> dict:
    return load_artifact()


@pytest.fixture(scope="module")
def scored(artifact, equipment) -> pd.DataFrame:
    df, _ = equipment
    return score_equipment(artifact, df, threshold=artifact["threshold"])


def test_required_files_exist() -> None:
    assert DEFAULT_DATA_PATH.exists()
    assert DEFAULT_MODEL_PATH.exists()
    for name in ["app.py", "model.py", "utils.py", "requirements.txt", "README.md"]:
        assert (Path(__file__).parent / name).exists()


def test_dataset_loads_with_real_features(equipment) -> None:
    df, report = equipment
    assert len(df) == 10_000
    assert set(["air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]).issubset(df.columns)
    assert df["machine_failure"].isin([0, 1]).all()
    assert report["failure_count"] == 339


def test_missing_sensor_columns_are_rejected(equipment) -> None:
    df, _ = equipment
    with pytest.raises(IndustrialDataError, match="Missing required sensor fields"):
        validate_equipment_data(df.drop(columns=["torque_nm"]))


def test_empty_input_is_rejected() -> None:
    with pytest.raises(IndustrialDataError, match="empty"):
        validate_equipment_data(pd.DataFrame())


def _balanced_raw(equipment, healthy_rows: int = 40) -> pd.DataFrame:
    df, _ = equipment
    healthy = df[df["machine_failure"] == 0].head(healthy_rows)
    failed = df[df["machine_failure"] == 1].head(10)
    return pd.concat([healthy, failed], ignore_index=True)


def test_unexpected_type_values_are_removed(equipment) -> None:
    raw = _balanced_raw(equipment)
    raw.loc[0, "type"] = "X"
    clean, report = validate_equipment_data(raw, require_label=True)
    assert report["removed_invalid_type"] == 1
    assert clean["type"].isin(["L", "M", "H"]).all()
    assert len(clean) == len(raw) - 1


def test_duplicate_records_are_removed(equipment) -> None:
    raw = _balanced_raw(equipment, 20)
    raw = pd.concat([raw, raw.head(5)], ignore_index=True)
    clean, report = validate_equipment_data(raw, require_label=True)
    assert report["removed_duplicates"] == 5
    assert len(clean) == len(raw) - 5


def test_physically_invalid_sensor_values_are_removed(equipment) -> None:
    raw = _balanced_raw(equipment, 20)
    raw.loc[0, "rotational_speed_rpm"] = 99_999
    raw.loc[1, "air_temperature_k"] = -50
    clean, report = validate_equipment_data(raw, require_label=True)
    assert len(clean) == len(raw) - 2
    assert report["removed_invalid_sensor"] == 2


def test_labels_are_optional_for_scoring(equipment) -> None:
    df, _ = equipment
    raw = df.head(100).drop(columns=["machine_failure"])
    clean, report = validate_equipment_data(raw, require_label=False)
    assert "machine_failure" not in clean.columns
    assert report["failure_count"] is None
    assert len(clean) == 100


def test_training_requires_both_classes(equipment) -> None:
    df, _ = equipment
    healthy = df[df["machine_failure"] == 0].head(200)
    with pytest.raises(IndustrialDataError, match="both failed"):
        validate_equipment_data(healthy, require_label=True)


def test_engineered_features_are_correct(equipment) -> None:
    df, _ = equipment
    row = add_engineered_features(df.head(1)).iloc[0]
    expected_power = row["torque_nm"] * (2 * np.pi * row["rotational_speed_rpm"] / 60)
    assert row["temperature_delta_k"] == pytest.approx(row["process_temperature_k"] - row["air_temperature_k"])
    assert row["mechanical_power_w"] == pytest.approx(expected_power)
    assert row["torque_wear_index"] == pytest.approx(row["torque_nm"] * row["tool_wear_min"])
    assert row["type_encoded"] in [0, 1, 2]


def test_rolling_features_require_real_timestamps(equipment) -> None:
    df, _ = equipment
    untouched, cols = add_rolling_features(df.head(20))
    assert cols == []
    assert not any(c.endswith("rolling_mean_5") for c in untouched.columns)

    sample = df.head(30)[["air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]].copy()
    sample["timestamp"] = pd.date_range("2024-01-01 08:00", periods=30, freq="h")
    sample["equipment_id"] = "PRESS-01"
    rolled, rolling_cols = add_rolling_features(sample)
    assert len(rolling_cols) == 5
    assert "air_temperature_k_rolling_mean_5" in rolled.columns
    assert rolled["air_temperature_k_rolling_mean_5"].iloc[4] == pytest.approx(
        sample["air_temperature_k"].iloc[:5].mean()
    )


def test_udi_is_not_treated_as_time(equipment) -> None:
    df, _ = equipment
    _, cols = add_rolling_features(df)
    assert cols == []


def test_preprocessor_shape_and_finiteness(equipment) -> None:
    df, _ = equipment
    prep = EquipmentPreprocessor().fit(df.head(3000))
    matrix = prep.transform(df.head(50))
    assert matrix.shape == (50, len(MODEL_FEATURES))
    assert np.isfinite(matrix).all()


def test_preprocessor_handles_missing_engineered_input(equipment) -> None:
    df, _ = equipment
    prep = EquipmentPreprocessor().fit(df.head(1000))
    sample = df.iloc[[15]].copy()
    sample["torque_nm"] = np.nan
    matrix = prep.transform(sample)
    assert np.isfinite(matrix).all()


def test_single_equipment_prediction(artifact, equipment) -> None:
    df, _ = equipment
    result = score_equipment(artifact, df.head(1), threshold=artifact["threshold"])
    assert len(result) == 1
    assert 0 <= result["FailureProbability"].iloc[0] <= 1
    assert 0 <= result["HealthScore"].iloc[0] <= 100
    assert result["RiskLevel"].iloc[0] in ["Healthy", "Watch", "High predicted risk", "Critical predicted risk"]
    assert isinstance(result["Recommendation"].iloc[0], str)
    assert result["Recommendation"].iloc[0]


def test_single_raw_sensor_payload_is_scored(artifact, equipment) -> None:
    """The interactive monitor submits raw sensors, without engineered columns."""
    df, _ = equipment
    raw_row = df.head(1)[
        [
            "udi",
            "product_id",
            "type",
            "air_temperature_k",
            "process_temperature_k",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
        ]
    ]
    result = score_equipment(artifact, raw_row, threshold=artifact["threshold"])
    assert len(result) == 1
    assert np.isfinite(result["HealthScore"].iloc[0])
    assert result["Recommendation"].iloc[0]


def test_batch_scoring_ranges_and_alignment(scored) -> None:
    assert len(scored) == 10_000
    assert scored["FailureProbability"].between(0, 1).all()
    assert scored["AnomalyScore"].between(0, 1).all()
    assert scored["HealthScore"].between(0, 100).all()
    assert scored["RiskLevel"].notna().all()
    assert scored["udi"].is_monotonic_increasing


def test_health_formula_is_explicit(artifact, equipment) -> None:
    df, _ = equipment
    scored = score_equipment(artifact, df.head(25), threshold=artifact["threshold"])
    expected = 100 * (
        1
        - 0.60 * scored["FailureProbability"]
        - 0.25 * scored["AnomalyScore"]
        - 0.15 * scored["SensorPenalty"]
    )
    assert np.allclose(scored["HealthScore"], np.clip(expected, 0, 100))


def test_risk_levels_follow_defined_bands() -> None:
    assert risk_level(0.9, 90, 0.5) == "Critical predicted risk"
    assert risk_level(0.6, 70, 0.5) == "High predicted risk"
    assert risk_level(0.2, 75, 0.5) == "Watch"
    assert risk_level(0.05, 95, 0.5) == "Healthy"


def test_recommendations_are_rule_based(equipment) -> None:
    df, _ = equipment
    row = df.sort_values("tool_wear_min", ascending=False).head(1).iloc[0].copy()
    row["FailureProbability"] = 0.8
    row["AnomalyScore"] = 0.9
    actions = equipment_recommendations(row)
    assert 1 <= len(actions) <= 4
    assert any("tool" in action.lower() or "maintenance" in action.lower() for action in actions)


def test_anomaly_detector_separates_signal(scored) -> None:
    assert scored["AnomalyScore"].nunique() > 20
    assert scored["AnomalyScore"].max() >= 0.75
    assert (scored["AnomalyScore"] >= 0.75).sum() > 0


def test_saved_metrics_are_actual(artifact) -> None:
    evaluation = artifact["evaluation"]
    metrics = classification_metrics(
        evaluation["y_test"], evaluation["selected_test_scores"], artifact["threshold"]
    )
    assert metrics["pr_auc"] == pytest.approx(artifact["metrics"]["pr_auc"], rel=1e-9)
    assert 0.5 < metrics["roc_auc"] <= 1
    assert 0 < metrics["pr_auc"] <= 1
    assert metrics["support"] == artifact["split"]["test_rows"]


def test_model_selection_uses_validation_pr_auc(artifact) -> None:
    comparison = artifact["comparison"]
    best = max(comparison, key=lambda name: comparison[name]["raw_validation_pr_auc"])
    assert best == artifact["model_name"]
    assert artifact["split"]["method"].startswith("stratified")
    assert artifact["split"]["train_rows"] > artifact["split"]["validation_rows"]


def test_test_partition_udis_are_recorded(artifact) -> None:
    assert len(artifact["split"]["test_udi"]) == artifact["split"]["test_rows"]
    assert len(set(artifact["split"]["test_udi"])) == len(artifact["split"]["test_udi"])


def test_metadata_matches_artifact(artifact) -> None:
    metadata = load_metadata()
    assert metadata["model_name"] == artifact["model_name"]
    assert metadata["threshold"] == pytest.approx(artifact["threshold"])
    assert metadata["metrics"]["pr_auc"] == pytest.approx(artifact["metrics"]["pr_auc"])
    assert metadata["validation_design"].startswith("Stratified")


def test_feature_labels_cover_model_features() -> None:
    assert set(MODEL_FEATURES).issubset(FEATURE_LABELS.keys())


def test_pdf_report_generation(artifact, scored) -> None:
    subset = scored.head(2000)
    summary = {
        "assets": len(subset),
        "mean_health": float(subset["HealthScore"].mean()),
        "critical": int((subset["RiskLevel"] == "Critical predicted risk").sum()),
        "high": int((subset["RiskLevel"] == "High predicted risk").sum()),
        "watch": int((subset["RiskLevel"] == "Watch").sum()),
        "healthy": int((subset["RiskLevel"] == "Healthy").sum()),
        "anomalies": int((subset["AnomalyScore"] >= 0.75).sum()),
    }
    pdf = build_pdf_report(
        artifact["metrics"],
        artifact["comparison"],
        summary,
        subset.sort_values("HealthScore").head(20),
        artifact["threshold"],
        artifact["model_name"],
        len(subset),
    )
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 4_000


def test_equipment_csv_export(scored) -> None:
    payload = equipment_csv(scored.head(20))
    text = payload.decode("utf-8-sig")
    assert text.count("\n") == 21
    assert "FailureProbability" in text
    assert "Recommendation" in text


def _app() -> AppTest:
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    return at


def test_streamlit_home_renders() -> None:
    at = _app()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["nexgen_page"] == "Industrial Control Center"
    assert any(button.label == "Industrial Control Center" for button in at.button)


@pytest.mark.parametrize(
    "page", ["Equipment Monitor", "Sensor Intelligence", "Failure Prediction", "Maintenance Reports"]
)
def test_streamlit_pages_render(page: str) -> None:
    at = _app()
    labels = [button.label for button in at.button]
    at.button[labels.index(page)].click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["nexgen_page"] == page


def test_failure_prediction_batch_button() -> None:
    at = _app()
    labels = [button.label for button in at.button]
    at.button[labels.index("Failure Prediction")].click().run()
    labels = [button.label for button in at.button]
    assert "Load held-out benchmark batch" in labels
    at.button[labels.index("Load held-out benchmark batch")].click().run()
    assert not at.exception
    assert "nexgen_batch" in at.session_state
    assert len(at.session_state["nexgen_batch"]["data"]) == 2000


def test_report_interface_generates_pdf() -> None:
    at = _app()
    labels = [button.label for button in at.button]
    at.button[labels.index("Maintenance Reports")].click().run()
    labels = [button.label for button in at.button]
    assert "Generate maintenance report (PDF)" in labels
    at.button[labels.index("Generate maintenance report (PDF)")].click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["nexgen_pdf"].startswith(b"%PDF")
