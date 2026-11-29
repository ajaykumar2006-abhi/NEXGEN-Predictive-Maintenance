"""Industrial data, health scoring, presentation and reporting utilities for NEXGEN."""
from __future__ import annotations

import base64
import functools
import io
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
DEFAULT_DATA_PATH = DATA_DIR / "ai4i2020.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "maintenance_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

CHARCOAL = "#171717"
SURFACE = "#262626"
SURFACE_2 = "#303030"
AMBER = "#F59E0B"
STEEL = "#64748B"
GREEN = "#22C55E"
RED = "#DC2626"
TEXT = "#F5F5F4"
MUTED = "#A8A29E"
BORDER = "#3F3F3F"
FONT = "Roboto"

REQUIRED_SENSORS = [
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
TARGET = "machine_failure"
SENSOR_LABELS = {
    "air_temperature_k": "Air temperature (K)",
    "process_temperature_k": "Process temperature (K)",
    "rotational_speed_rpm": "Rotational speed (rpm)",
    "torque_nm": "Torque (Nm)",
    "tool_wear_min": "Tool wear (min)",
}
MODEL_FEATURES = [
    "type_encoded",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temperature_delta_k",
    "mechanical_power_w",
    "torque_wear_index",
    "thermal_stress_index",
    "torque_speed_ratio",
]
FEATURE_LABELS = {
    "type_encoded": "Product quality class",
    "air_temperature_k": "Air temperature",
    "process_temperature_k": "Process temperature",
    "rotational_speed_rpm": "Rotational speed",
    "torque_nm": "Torque",
    "tool_wear_min": "Tool wear",
    "temperature_delta_k": "Temperature differential",
    "mechanical_power_w": "Mechanical power",
    "torque_wear_index": "Torque × wear index",
    "thermal_stress_index": "Thermal stress index",
    "torque_speed_ratio": "Torque / speed ratio",
}
TYPE_MAP = {"L": 0, "M": 1, "H": 2}


class IndustrialDataError(ValueError):
    """A user-facing industrial dataset or model error."""


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    aliases = {}
    for col in out.columns:
        key = re.sub(r"[^a-z0-9]", "", col.lower())
        mapping = {
            "udi": "udi",
            "productid": "product_id",
            "type": "type",
            "airtemperaturek": "air_temperature_k",
            "processtemperaturek": "process_temperature_k",
            "rotationalspeedrpm": "rotational_speed_rpm",
            "torquenm": "torque_nm",
            "toolwearmin": "tool_wear_min",
            "machinefailure": "machine_failure",
            "twf": "twf",
            "hdf": "hdf",
            "pwf": "pwf",
            "osf": "osf",
            "rnf": "rnf",
            "timestamp": "timestamp",
            "datetime": "timestamp",
            "date": "timestamp",
            "recordedat": "timestamp",
            "equipmentid": "equipment_id",
            "machineid": "equipment_id",
            "assetid": "equipment_id",
            "deviceid": "equipment_id",
        }
        if key in mapping and mapping[key] not in aliases.values():
            aliases[col] = mapping[key]
    return out.rename(columns=aliases)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["type_encoded"] = out["type"].map(TYPE_MAP).fillna(1).astype(int)
    out["temperature_delta_k"] = out["process_temperature_k"] - out["air_temperature_k"]
    out["mechanical_power_w"] = out["torque_nm"] * (2 * np.pi * out["rotational_speed_rpm"] / 60.0)
    out["torque_wear_index"] = out["torque_nm"] * out["tool_wear_min"]
    out["thermal_stress_index"] = out["temperature_delta_k"] * (out["rotational_speed_rpm"] / 1000.0)
    out["torque_speed_ratio"] = out["torque_nm"] / (out["rotational_speed_rpm"] / 1000.0 + 1e-6)
    return out


def add_rolling_features(df: pd.DataFrame, window: int = 5) -> tuple[pd.DataFrame, list[str]]:
    """Add past-inclusive rolling sensor features only when a real timestamp exists.

    If an equipment identifier exists, rolling is computed independently per asset.
    The record index / UDI is never treated as time.
    """
    if "timestamp" not in df.columns or df["timestamp"].isna().all():
        return df.copy(), []
    out = df.copy()
    out["_row_order"] = np.arange(len(out))
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp")
    rolling_cols: list[str] = []
    sensors = ["air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]
    if "equipment_id" in out.columns:
        grouped = out.groupby("equipment_id", dropna=False, sort=False)
    else:
        grouped = out.groupby(lambda _: "all")
    for sensor in sensors:
        col = f"{sensor}_rolling_mean_{window}"
        series = grouped[sensor].transform(lambda s: s.rolling(window, min_periods=2).mean())
        out[col] = series
        rolling_cols.append(col)
    out = out.sort_values("_row_order").drop(columns="_row_order").reset_index(drop=True)
    return out, rolling_cols


def validate_equipment_data(raw: pd.DataFrame, require_label: bool = False) -> tuple[pd.DataFrame, dict]:
    """Validate industrial sensor records without inventing missing sensors."""
    if raw is None or len(raw) == 0:
        raise IndustrialDataError("The sensor file is empty.")
    if len(raw) > 100_000:
        raise IndustrialDataError("The file exceeds the 100,000-row workspace limit.")
    df = normalize_columns(raw)
    required = REQUIRED_SENSORS + ([TARGET] if require_label else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise IndustrialDataError(
            "Missing required sensor fields: " + ", ".join(missing) + ". Expected type, air/process temperatures, "
            "rotational speed, torque, tool wear" + (" and Machine failure." if require_label else ".")
        )
    original_rows = len(df)
    df = df.dropna(subset=required)
    missing_removed = original_rows - len(df)
    before_dupes = len(df)
    df = df.drop_duplicates()
    duplicates_removed = before_dupes - len(df)

    df["type"] = df["type"].astype(str).str.strip().str.upper()
    before_type = len(df)
    df = df[df["type"].isin(["L", "M", "H"])]
    invalid_type_removed = before_type - len(df)
    numeric = [
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    ] + ([TARGET] if TARGET in df.columns else [])
    before_numeric = len(df)
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=numeric)
    numeric_removed = before_numeric - len(df)

    before_invalid = len(df)
    df = df[
        df["air_temperature_k"].between(200, 500)
        & df["process_temperature_k"].between(200, 500)
        & df["rotational_speed_rpm"].between(0, 20_000)
        & df["torque_nm"].between(0, 1_000)
        & df["tool_wear_min"].between(0, 2_000)
    ]
    invalid_sensor_removed = before_invalid - len(df)
    if TARGET in df.columns:
        before_label = len(df)
        df = df[df[TARGET].isin([0, 1])]
        df[TARGET] = df[TARGET].astype(int)
        invalid_sensor_removed += before_label - len(df)
    if df.empty:
        raise IndustrialDataError("No valid equipment records remain after validation.")
    if require_label and df[TARGET].nunique() < 2:
        raise IndustrialDataError("Training data must contain both failed and non-failed equipment records.")

    if "udi" not in df.columns:
        df["udi"] = np.arange(1, len(df) + 1)
    df["udi"] = pd.to_numeric(df["udi"], errors="coerce").fillna(pd.Series(np.arange(1, len(df) + 1))).astype(int)
    if "product_id" not in df.columns:
        df["product_id"] = "Unspecified"
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.reset_index(drop=True)
    df = add_engineered_features(df)
    report = {
        "original_rows": int(original_rows),
        "valid_rows": int(len(df)),
        "removed_missing": int(missing_removed),
        "removed_duplicates": int(duplicates_removed),
        "removed_invalid_type": int(invalid_type_removed),
        "removed_invalid_numeric": int(numeric_removed),
        "removed_invalid_sensor": int(invalid_sensor_removed),
        "removed_total": int(original_rows - len(df)),
        "failure_count": int(df[TARGET].sum()) if TARGET in df.columns else None,
        "failure_rate": float(df[TARGET].mean() * 100) if TARGET in df.columns else None,
        "has_timestamp": bool("timestamp" in df.columns and df["timestamp"].notna().any()),
        "has_equipment_id": bool("equipment_id" in df.columns),
    }
    return df, report


def read_sensor_csv(uploaded, require_label: bool = False) -> tuple[pd.DataFrame, dict]:
    if uploaded is None:
        raise IndustrialDataError("No sensor file was supplied.")
    if hasattr(uploaded, "size") and uploaded.size > 25 * 1024 * 1024:
        raise IndustrialDataError("The upload is larger than 25 MB. Use a smaller sensor extract.")
    try:
        raw = pd.read_csv(uploaded, encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            if hasattr(uploaded, "seek"):
                uploaded.seek(0)
            raw = pd.read_csv(uploaded, encoding="latin-1")
        except Exception as exc:
            raise IndustrialDataError("The file could not be decoded as CSV.") from exc
    except pd.errors.EmptyDataError as exc:
        raise IndustrialDataError("The uploaded CSV is empty.") from exc
    except Exception as exc:
        raise IndustrialDataError("The file could not be read as a CSV sensor table.") from exc
    return validate_equipment_data(raw, require_label=require_label)


@st.cache_data(show_spinner=False)
def load_default_equipment() -> tuple[pd.DataFrame, dict]:
    if not DEFAULT_DATA_PATH.exists():
        raise IndustrialDataError(
            "The bundled AI4I equipment benchmark is missing. Restore data/ai4i2020.csv or upload a sensor CSV."
        )
    raw = pd.read_csv(DEFAULT_DATA_PATH)
    return validate_equipment_data(raw, require_label=True)


def sensor_penalty_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Transparent engineering-condition penalties on a 0–1 scale.

    These heuristics are used only in the health score. They never change the
    supervised failure probability.
    """
    out = pd.DataFrame(index=df.index)
    out["thermal_gap_penalty"] = np.clip((8.6 - df["temperature_delta_k"]) / 8.6, 0, 1)
    out["tool_wear_penalty"] = np.clip(df["tool_wear_min"] / 240.0, 0, 1)
    power = df["mechanical_power_w"]
    out["power_band_penalty"] = np.where(
        power < 3_500,
        np.clip((3_500 - power) / 3_500, 0, 1),
        np.where(power > 9_000, np.clip((power - 9_000) / 9_000, 0, 1), 0.0),
    )
    thresholds = df["type"].map({"L": 11_000, "M": 12_000, "H": 13_000}).fillna(12_000)
    out["overstrain_penalty"] = np.clip(df["torque_wear_index"] / thresholds, 0, 1)
    return out


def equipment_health(artifact: dict[str, Any], df: pd.DataFrame, probability: np.ndarray, anomaly_norm: np.ndarray) -> pd.DataFrame:
    penalties = sensor_penalty_frame(df)
    sensor_penalty = penalties.mean(axis=1).to_numpy()
    health = 100.0 * (1.0 - (0.60 * np.asarray(probability) + 0.25 * np.asarray(anomaly_norm) + 0.15 * sensor_penalty))
    out = pd.DataFrame(
        {
            "SensorPenalty": sensor_penalty,
            "HealthScore": np.clip(health, 0, 100),
        },
        index=df.index,
    )
    return out


def risk_level(probability: float, health: float, threshold: float) -> str:
    if probability >= max(threshold, 0.65) or health < 40:
        return "Critical predicted risk"
    if probability >= threshold or health < 60:
        return "High predicted risk"
    if probability >= max(0.10, threshold * 0.50) or health < 80:
        return "Watch"
    return "Healthy"


def risk_color(level: str) -> str:
    return {
        "Critical predicted risk": RED,
        "High predicted risk": "#F97316",
        "Watch": AMBER,
        "Healthy": GREEN,
    }.get(level, MUTED)


def equipment_recommendations(row: pd.Series) -> list[str]:
    """Rule-based maintenance guidance derived from real sensor conditions."""
    actions: list[str] = []
    if float(row.get("FailureProbability", 0)) >= float(row.get("_threshold", 0.5)):
        actions.append("Route to maintenance review: model risk is at or above the operating threshold.")
    if float(row["tool_wear_min"]) >= 200:
        actions.append("Inspect and plan tool replacement; tool wear is in the high-wear zone.")
    elif float(row["tool_wear_min"]) >= 160:
        actions.append("Check tool condition at the next planned stop.")
    if float(row["temperature_delta_k"]) < 8.6:
        actions.append("Inspect cooling and heat dissipation; the process-to-air temperature gap is narrow.")
    power = float(row["mechanical_power_w"])
    if power < 3_500 or power > 9_000:
        actions.append("Inspect drive load and power delivery; mechanical power is outside the typical band.")
    threshold = {"L": 11_000, "M": 12_000, "H": 13_000}.get(str(row["type"]), 12_000)
    if float(row["torque_wear_index"]) > threshold * 0.9:
        actions.append("Reduce overstrain exposure and inspect the tool/workpiece interface.")
    if float(row.get("AnomalyScore", 0)) >= 0.75:
        actions.append("Verify sensor calibration and inspect the asset for an unusual operating pattern.")
    if not actions:
        actions.append("Continue scheduled condition monitoring; no rule-based intervention is indicated.")
    return actions[:4]


def score_equipment(artifact: dict[str, Any], df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    if df.empty:
        raise IndustrialDataError("There are no equipment records to assess.")
    use_threshold = float(artifact["threshold"] if threshold is None else threshold)
    # Single-record payloads arrive with raw sensor fields only. Derive the same
    # engineering features used for health scoring and rule-based guidance.
    prepared = add_engineered_features(df)
    X = artifact["preprocessor"].transform(df)
    raw = artifact["model"].predict_proba(X)[:, 1]
    calibrator = artifact.get("calibrator")
    if calibrator is not None:
        raw = calibrator.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]
    probability = np.clip(raw, 0, 1)
    anomaly_raw = -artifact["anomaly_model"].score_samples(X)
    low, high = artifact["anomaly_bounds"]
    anomaly_norm = np.clip((anomaly_raw - low) / max(high - low, 1e-9), 0, 1)
    health_frame = equipment_health(artifact, prepared, probability, anomaly_norm)
    scored = prepared.copy()
    scored["FailureProbability"] = probability
    scored["AnomalyScore"] = anomaly_norm
    scored["SensorPenalty"] = health_frame["SensorPenalty"].to_numpy()
    scored["HealthScore"] = health_frame["HealthScore"].to_numpy()
    scored["RiskLevel"] = [
        risk_level(p, h, use_threshold)
        for p, h in zip(scored["FailureProbability"], scored["HealthScore"], strict=False)
    ]
    scored["_threshold"] = use_threshold
    scored["Recommendation"] = scored.apply(lambda row: " ".join(equipment_recommendations(row)), axis=1)
    scored.drop(columns="_threshold", inplace=True)
    return scored


def classification_metrics(y_true, probabilities, threshold: float = 0.5) -> dict[str, float | int]:
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= threshold).astype(int)
    cm = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else 0.0,
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
        "flagged": int(tp + fp),
        "support": int(len(y_true)),
    }


def threshold_curve(y_true, probabilities) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support

    rows = []
    for threshold in np.round(np.arange(0.05, 0.96, 0.025), 3):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, (probabilities >= threshold).astype(int), average="binary", zero_division=0
        )
        rows.append({"threshold": threshold, "precision": p, "recall": r, "f1": f})
    return pd.DataFrame(rows)


def pr_curve(y_true, probabilities) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_curve

    p, r, _ = precision_recall_curve(y_true, probabilities)
    return pd.DataFrame({"precision": p, "recall": r})


def roc_curve_frame(y_true, probabilities) -> pd.DataFrame:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr})


def chart_style(fig: go.Figure, height: int = 340, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=26, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Roboto, sans-serif", color=TEXT, size=11.5),
        colorway=[AMBER, "#94A3B8", GREEN, RED, "#FCD34D"],
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=10)),
        hoverlabel=dict(bgcolor=SURFACE_2, font_color=TEXT, bordercolor=AMBER),
        transition=dict(duration=220),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=BORDER,
        tickfont=dict(size=10, color=MUTED),
        title_font=dict(size=10, color=MUTED),
    )
    fig.update_yaxes(
        gridcolor="rgba(168,162,158,.10)",
        zeroline=False,
        linecolor=BORDER,
        tickfont=dict(size=10, color=MUTED),
        title_font=dict(size=10, color=MUTED),
    )
    return fig


def kpi_card(label: str, value: str, note: str = "", color: str = AMBER) -> str:
    note_html = f'<div class="nexgen-kpi-note">{escape(note)}</div>' if note else ""
    return (
        f'<div class="nexgen-kpi" style="--metric:{color}">'
        f'<div class="nexgen-kpi-label">{escape(label)}</div>'
        f'<div class="nexgen-kpi-value">{escape(value)}</div>'
        f"{note_html}</div>"
    )


def page_intro(code: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="nexgen-page-intro"><div class="nexgen-code">{escape(code)}</div>'
        f"<h1>{escape(title)}</h1><p>{escape(description)}</p></div>",
        unsafe_allow_html=True,
    )


def section_title(title: str, description: str = "") -> None:
    desc = f"<span>{escape(description)}</span>" if description else ""
    st.markdown(
        f'<div class="nexgen-section"><h3>{escape(title)}</h3>{desc}</div>',
        unsafe_allow_html=True,
    )


@functools.lru_cache(maxsize=8)
def _font_data_uri(filename: str) -> str:
    path = ASSETS_DIR / "fonts" / filename
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:font/woff2;base64,{encoded}"


def load_css() -> str:
    rajdhani_regular = _font_data_uri("Rajdhani-Regular.woff2")
    rajdhani_semibold = _font_data_uri("Rajdhani-SemiBold.woff2")
    rajdhani_bold = _font_data_uri("Rajdhani-Bold.woff2")
    roboto = _font_data_uri("Roboto.woff2")
    return f"""
<style>
@font-face {{
  font-family:'Rajdhani'; src:url('{rajdhani_regular}') format('woff2'); font-weight:400; font-style:normal; font-display:swap;
}}
@font-face {{
  font-family:'Rajdhani'; src:url('{rajdhani_semibold}') format('woff2'); font-weight:600; font-style:normal; font-display:swap;
}}
@font-face {{
  font-family:'Rajdhani'; src:url('{rajdhani_bold}') format('woff2'); font-weight:700; font-style:normal; font-display:swap;
}}
@font-face {{
  font-family:'Roboto'; src:url('{roboto}') format('woff2'); font-weight:100 900; font-style:normal; font-display:swap;
}}
html, body, [class*="css"], .stApp {{ font-family:'Roboto','Segoe UI',sans-serif; }}
.stApp {{
  background:
    linear-gradient(90deg, rgba(245,158,11,.035) 1px, transparent 1px),
    linear-gradient(rgba(245,158,11,.018) 1px, transparent 1px),
    {CHARCOAL};
  background-size: 80px 80px, 80px 80px, auto;
  color:{TEXT};
}}
h1, h2, h3, h4, h5, h6 {{ font-family:'Rajdhani','Segoe UI',sans-serif !important; color:{TEXT}; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ display:none; }}
header[data-testid="stHeader"] {{ background:rgba(23,23,23,.96); border-bottom:1px solid {BORDER}; }}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display:none !important; }}
.block-container {{ max-width:1500px; padding:3.05rem 2.2rem 4rem; }}
p, .stMarkdown p, label, span {{ color:{TEXT}; }}
[data-testid="stCaptionContainer"] p {{ color:{MUTED} !important; }}
hr {{ border-color:{BORDER}; }}
.nexgen-topbar {{
  display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid {BORDER};
  padding:.15rem 0 .85rem; margin-bottom:.6rem; gap:1rem;
}}
.nexgen-logo {{ display:flex; align-items:center; gap:13px; }}
.nexgen-mark {{
  width:39px; height:39px; border:1px solid {AMBER}; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg, rgba(245,158,11,.2), rgba(245,158,11,.03)); position:relative;
}}
.nexgen-mark:before {{ content:''; width:14px; height:14px; border:2px solid {AMBER}; border-radius:50%; }}
.nexgen-mark:after {{ content:''; position:absolute; width:2px; height:23px; background:{AMBER}; }}
.nexgen-name {{ font-family:'Rajdhani'; font-size:23px; font-weight:700; letter-spacing:.19em; color:{TEXT}; line-height:1; }}
.nexgen-sub {{ color:{MUTED}; font-size:9px; letter-spacing:.14em; text-transform:uppercase; margin-top:4px; }}
.nexgen-plant {{ display:flex; align-items:center; gap:1.1rem; font-family:'Rajdhani'; font-size:11px; color:{MUTED}; letter-spacing:.05em; }}
.nexgen-led {{ width:7px; height:7px; border-radius:50%; background:{AMBER}; display:inline-block; margin-right:6px; box-shadow:0 0 8px rgba(245,158,11,.6); }}
.nexgen-benchmark {{ border:1px solid {BORDER}; padding:2px 7px; font-size:9px; color:{AMBER}; letter-spacing:.08em; }}
.nexgen-hero {{
  background:
    radial-gradient(620px 240px at 95% 0%, rgba(245,158,11,.10), transparent 72%),
    repeating-linear-gradient(135deg, rgba(255,255,255,.022) 0px, rgba(255,255,255,.022) 1px, transparent 1px, transparent 9px),
    linear-gradient(120deg, #1C1C1C, #222 65%, #1A1A1A);
  border:1px solid {BORDER}; border-left:4px solid {AMBER}; padding:1.55rem 1.7rem; margin:.65rem 0 1.15rem;
  position:relative; overflow:hidden;
}}
.nexgen-hero:after {{
  content:'ASSET HEALTH / CONDITION MONITORING'; position:absolute; right:1.2rem; bottom:.6rem;
  color:rgba(245,158,11,.25); font-family:'Rajdhani'; font-size:10px; letter-spacing:.16em;
}}
.nexgen-hero .tag {{ color:{AMBER}; font-family:'Rajdhani'; font-weight:600; font-size:10px; letter-spacing:.15em; text-transform:uppercase; }}
.nexgen-hero h1 {{ font-size:2rem; line-height:1.1; margin:.45rem 0 .5rem; max-width:830px; letter-spacing:.01em; }}
.nexgen-hero p {{ color:#C7C2BC; font-size:.84rem; max-width:780px; margin:0; line-height:1.6; }}
.nexgen-hero-meta {{ margin-top:.85rem; display:flex; gap:1.4rem; flex-wrap:wrap; color:{MUTED}; font-size:10px; text-transform:uppercase; letter-spacing:.06em; }}
.nexgen-hero-meta strong {{ color:{AMBER}; font-family:'Rajdhani'; font-size:13px; }}
.nexgen-stations {{ margin:.6rem 0 1rem; }}
.nexgen-stations .stButton > button {{
  width:100%; border-radius:0; border:1px solid {BORDER}; border-bottom:3px solid transparent; background:{SURFACE};
  color:{MUTED}; font-family:'Rajdhani'; font-size:12px; font-weight:600; letter-spacing:.06em;
  padding:.48rem .35rem; text-transform:uppercase;
}}
.nexgen-stations .stButton > button:hover {{ border-color:{AMBER}; color:{TEXT}; background:{SURFACE_2}; }}
.nexgen-stations .stButton > button[kind="primary"] {{ border-bottom-color:{AMBER}; color:{TEXT}; background:#2E2A24; }}
.nexgen-page-intro {{ border-bottom:1px solid {BORDER}; padding-bottom:.75rem; margin:1rem 0 1.05rem; }}
.nexgen-page-intro h1 {{ font-size:1.75rem; letter-spacing:.03em; margin:.1rem 0 .2rem; text-transform:uppercase; }}
.nexgen-page-intro p {{ margin:0; color:{MUTED}; max-width:940px; font-size:.82rem; line-height:1.55; }}
.nexgen-code {{ color:{AMBER}; font-family:'Rajdhani'; font-size:10px; letter-spacing:.16em; text-transform:uppercase; }}
.nexgen-section {{ margin:1.15rem 0 .45rem; display:flex; align-items:baseline; gap:.75rem; }}
.nexgen-section h3 {{ font-size:.95rem; letter-spacing:.07em; text-transform:uppercase; margin:0; color:{TEXT}; font-weight:600; }}
.nexgen-section span {{ color:{MUTED}; font-size:.72rem; }}
.nexgen-kpi {{
  background:{SURFACE}; border:1px solid {BORDER}; border-top:2px solid var(--metric);
  padding:.82rem .9rem .8rem; min-height:99px; position:relative; border-radius:1px; overflow:hidden;
  animation:nexgenFade .26s ease both;
}}
.nexgen-kpi:before {{ content:''; position:absolute; top:5px; right:5px; width:3px; height:3px; background:var(--metric); opacity:.55; }}
.nexgen-kpi-label {{ color:{MUTED}; font-size:9px; font-weight:500; letter-spacing:.11em; text-transform:uppercase; }}
.nexgen-kpi-value {{ font-family:'Rajdhani'; color:var(--metric); font-size:clamp(1.28rem,1.6vw,1.72rem); font-weight:700; line-height:1.05; margin-top:.33rem; letter-spacing:.01em; overflow-wrap:break-word; }}
.nexgen-kpi-note {{ color:{MUTED}; font-size:.69rem; margin-top:.38rem; }}
@keyframes nexgenFade {{ from {{ opacity:0; transform:translateY(4px); }} to {{ opacity:1; transform:none; }} }}
.nexgen-disclaimer {{
  background:rgba(245,158,11,.06); border:1px solid rgba(245,158,11,.26); border-left:3px solid {AMBER};
  padding:.62rem .8rem; color:#E7D4B4; font-size:.74rem; line-height:1.55;
}}
.nexgen-note {{
  background:rgba(100,116,139,.10); border:1px solid {BORDER}; border-left:3px solid {STEEL};
  padding:.62rem .8rem; color:#D6D3D1; font-size:.74rem; line-height:1.55;
}}
.nexgen-badge {{
  display:inline-block; padding:2px 7px; border:1px solid currentColor; font-family:'Rajdhani';
  font-size:10px; font-weight:600; letter-spacing:.07em; text-transform:uppercase; border-radius:1px;
}}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  background:{SURFACE}; color:{TEXT}; border:1px solid {STEEL}; border-radius:0;
  font-family:'Rajdhani'; font-size:.77rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase;
  padding:.4rem .8rem; transition:border-color .15s ease, background .15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{
  border-color:{AMBER}; color:{AMBER}; background:#2D2A25;
}}
.stDownloadButton > button {{ border-color:{AMBER}; color:{AMBER}; background:rgba(245,158,11,.08); }}
.stDownloadButton > button:hover {{ background:{AMBER}; color:#1A1408; }}
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .stNumberInput input, .stTextInput input {{
  background:{SURFACE} !important; border-color:{BORDER} !important; color:{TEXT} !important; border-radius:0 !important;
}}
[data-baseweb="popover"] * {{ background:{SURFACE}; color:{TEXT}; }}
[data-testid="stFileUploader"] {{ background:{SURFACE}; border:1px solid {BORDER}; padding:.35rem; }}
[data-testid="stFileUploaderDropzone"] {{ background:#1F1F1F !important; border:1px dashed {BORDER} !important; }}
[data-testid="stFileUploaderDropzone"] button {{ background:rgba(245,158,11,.10) !important; color:{AMBER} !important; border:1px solid {AMBER} !important; border-radius:0 !important; }}
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span {{ color:{MUTED} !important; }}
[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:0; }}
[data-testid="stAlert"] {{ border-radius:1px; }}
[data-testid="stExpander"] {{ border:1px solid {BORDER}; border-radius:0; background:{SURFACE}; }}
[data-testid="stExpander"] summary p {{ color:{TEXT} !important; }}
[data-testid="stMetricValue"] {{ font-family:'Rajdhani'; color:{AMBER}; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.2rem; border-bottom:1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ background:transparent; color:{MUTED}; font-family:'Rajdhani'; font-size:11px; letter-spacing:.05em; text-transform:uppercase; padding:.45rem .7rem; }}
.stTabs [aria-selected="true"] {{ color:{AMBER}; border-bottom:2px solid {AMBER}; }}
.js-plotly-plot .plotly .modebar {{ opacity:.12; }}
.js-plotly-plot .plotly .modebar:hover {{ opacity:1; }}
.nexgen-guidance {{ border-left:3px solid {AMBER}; padding:.2rem 0 .2rem .75rem; margin:.35rem 0; color:#D6D3D1; font-size:.8rem; }}
.nexgen-divider {{ height:1px; background:linear-gradient(90deg, {AMBER}, {BORDER} 40%, transparent); margin:1rem 0; }}
@media (max-width:900px) {{ .block-container {{ padding:3rem .8rem 3rem; }} .nexgen-hero h1 {{ font-size:1.5rem; }} }}
</style>
"""


def _pdf_styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "NexTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#F5F5F4"),
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "code": ParagraphStyle(
            "NexCode",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#F59E0B"),
            spaceAfter=6,
        ),
        "sub": ParagraphStyle(
            "NexSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=12,
            textColor=colors.HexColor("#C7C2BC"),
        ),
        "h2": ParagraphStyle(
            "NexH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#171717"),
            spaceBefore=11,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "NexBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.3,
            leading=12,
            textColor=colors.HexColor("#262626"),
        ),
        "small": ParagraphStyle(
            "NexSmall",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7,
            leading=9.5,
            textColor=colors.HexColor("#57534E"),
        ),
    }


def build_pdf_report(
    metrics: dict,
    comparison: dict,
    summary: dict,
    top_assets: pd.DataFrame,
    threshold: float,
    model_name: str,
    row_count: int,
) -> bytes:
    """Generate an industrial maintenance PDF from evaluated data."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="NEXGEN Industrial Maintenance Report",
        author="NEXGEN Industrial Analytics",
    )
    styles = _pdf_styles()
    header = Table(
        [
            [
                Paragraph("NEXGEN / INDUSTRIAL RELIABILITY", styles["code"]),
                Paragraph("AI4I 2020 BENCHMARK", ParagraphStyle("R", parent=styles["code"], alignment=2, textColor=colors.HexColor("#A8A29E"))),
            ],
            [Paragraph("Equipment Health & Failure Risk Report", styles["title"]), Paragraph("", styles["title"])],
            [
                Paragraph(
                    f"Model: {escape(model_name)} &nbsp;|&nbsp; Operating threshold: {threshold:.1%} &nbsp;|&nbsp; "
                    f"Records assessed: {row_count:,}",
                    styles["sub"],
                ),
                Paragraph("", styles["sub"]),
            ],
        ],
        colWidths=[132 * mm, 43 * mm],
    )
    header.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#171717")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#3F3F3F")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story = [
        header,
        Spacer(1, 10),
        Paragraph("Held-out model performance", styles["h2"]),
        Paragraph(
            "Metrics come from a stratified holdout of the public AI4I 2020 benchmark. The benchmark contains no "
            "genuine timestamps, so a chronological evaluation is not possible; this limitation is material.",
            styles["body"],
        ),
        Spacer(1, 4),
    ]
    metric_table = Table(
        [
            ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
            [
                f"{metrics.get('precision', 0):.3f}",
                f"{metrics.get('recall', 0):.3f}",
                f"{metrics.get('f1', 0):.3f}",
                f"{metrics.get('roc_auc', 0):.3f}",
                f"{metrics.get('pr_auc', 0):.3f}",
            ],
        ],
        colWidths=[35 * mm] * 5,
    )
    metric_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F59E0B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1A1408")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#FFFBEB")),
                ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#78350F")),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#FDE68A")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.extend(
        [
            metric_table,
            Spacer(1, 5),
            Paragraph(
                f"Confusion matrix: {metrics.get('true_positive', 0)} true positives, "
                f"{metrics.get('false_positive', 0)} false positives, {metrics.get('false_negative', 0)} false negatives, "
                f"{metrics.get('true_negative', 0)} true negatives at the operating threshold.",
                styles["sub"],
            ),
            Paragraph("Fleet snapshot", styles["h2"]),
            Paragraph(
                f"{summary['assets']:,} records assessed. Mean health score {summary['mean_health']:.1f}/100. "
                f"{summary['critical']:,} critical, {summary['high']:,} high, {summary['watch']:,} watch and "
                f"{summary['healthy']:,} healthy condition classifications. "
                f"{summary['anomalies']:,} records exceed the anomaly review threshold.",
                styles["body"],
            ),
            Paragraph("Priority equipment", styles["h2"]),
        ]
    )
    rows = [["UDI", "Type", "Health", "Probability", "Risk", "Tool wear"]]
    for _, row in top_assets.head(12).iterrows():
        rows.append(
            [
                str(row.get("udi", "—")),
                str(row.get("type", "—")),
                f"{row.get('HealthScore', 0):.1f}",
                f"{row.get('FailureProbability', 0):.2%}",
                str(row.get("RiskLevel", "")),
                f"{row.get('tool_wear_min', 0):.0f} min",
            ]
        )
    table = Table(rows, colWidths=[20 * mm, 16 * mm, 23 * mm, 28 * mm, 50 * mm, 33 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#262626")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#F5F5F4")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.3),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D6D3D1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFAF9")]),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#262626")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend(
        [
            table,
            Paragraph("Maintenance guidance", styles["h2"]),
            Paragraph(
                "Recommendations combine the model result with transparent engineering rules on tool wear, "
                "temperature differential, mechanical power and overstrain exposure. They are inspection prompts, "
                "not confirmed failure diagnoses. A high model probability or low health score requires a qualified "
                "maintenance review before intervention.",
                styles["body"],
            ),
            Paragraph("Dataset and limitations", styles["h2"]),
            Paragraph(
                "AI4I 2020 Predictive Maintenance Dataset is a synthetic benchmark published by UCI and modelled on "
                "an industrial milling process. It is not live factory telemetry. The data has no genuine timestamps, "
                "so the model uses a stratified holdout and static engineered features; rolling sensor windows are "
                "available only for uploads that contain real timestamps. The five failure-mode columns were excluded "
                "from model features to avoid target leakage. Sensor patterns in this benchmark may not transfer to a "
                "different machine or operating regime.",
                styles["small"],
            ),
            Paragraph(
                "Source: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, "
                "DOI 10.24432/C5HS5C, CC BY 4.0. Synthetic benchmark introduced by S. Matzka (2020).",
                styles["small"],
            ),
        ]
    )
    doc.build(story)
    return buffer.getvalue()


def equipment_csv(scored: pd.DataFrame) -> bytes:
    cols = [
        "udi",
        "type",
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        "FailureProbability",
        "AnomalyScore",
        "HealthScore",
        "RiskLevel",
        "Recommendation",
    ]
    cols = [c for c in cols if c in scored.columns]
    out = scored[cols].copy()
    out["FailureProbability"] = out["FailureProbability"].round(6)
    out["AnomalyScore"] = out["AnomalyScore"].round(6)
    out["HealthScore"] = out["HealthScore"].round(2)
    return out.to_csv(index=False).encode("utf-8-sig")
