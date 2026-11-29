"""NEXGEN — Predictive Maintenance & Industrial Analytics."""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import load_artifact
from utils import (
    AMBER,
    BORDER,
    GREEN,
    MUTED,
    RED,
    SENSOR_LABELS,
    STEEL,
    SURFACE_2,
    TEXT,
    IndustrialDataError,
    add_rolling_features,
    build_pdf_report,
    chart_style,
    equipment_csv,
    equipment_recommendations,
    kpi_card,
    load_css,
    load_default_equipment,
    page_intro,
    pr_curve,
    read_sensor_csv,
    risk_color,
    score_equipment,
    section_title,
)

st.set_page_config(
    page_title="NEXGEN | Industrial Reliability Console",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PAGES = [
    "Industrial Control Center",
    "Equipment Monitor",
    "Sensor Intelligence",
    "Failure Prediction",
    "Maintenance Reports",
]

st.markdown(load_css(), unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_artifact():
    return load_artifact()


@st.cache_data(show_spinner=False)
def get_benchmark():
    return load_default_equipment()


@st.cache_data(show_spinner=False)
def score_fleet(df: pd.DataFrame) -> pd.DataFrame:
    return score_equipment(get_artifact(), df, threshold=get_artifact()["threshold"])


try:
    artifact = get_artifact()
except IndustrialDataError as exc:
    st.markdown(
        '<div class="nexgen-topbar"><div class="nexgen-logo"><div class="nexgen-mark"></div>'
        '<div><div class="nexgen-name">NEXGEN</div><div class="nexgen-sub">Industrial reliability systems</div></div></div></div>',
        unsafe_allow_html=True,
    )
    st.error(str(exc))
    st.info("From the NEXGEN project folder, run `python model.py` to rebuild the model artifact.")
    st.stop()

try:
    benchmark_data, benchmark_report = get_benchmark()
except IndustrialDataError as exc:
    st.error(str(exc))
    st.stop()

if "nexgen_data" not in st.session_state:
    st.session_state["nexgen_data"] = benchmark_data
    st.session_state["nexgen_report"] = benchmark_report
    st.session_state["nexgen_source"] = "UCI AI4I 2020 benchmark"
if "nexgen_page" not in st.session_state:
    st.session_state["nexgen_page"] = PAGES[0]

active_data: pd.DataFrame = st.session_state["nexgen_data"]
active_report: dict = st.session_state.get("nexgen_report", benchmark_report)
active_source: str = st.session_state.get("nexgen_source", "UCI AI4I 2020 benchmark")
active_scored = score_fleet(active_data)
held_out_source = active_source == "UCI AI4I 2020 benchmark"
test_udis = set(artifact["split"].get("test_udi", []))
if held_out_source and test_udis:
    fleet_scored = active_scored[active_scored["udi"].isin(test_udis)].copy()
    fleet_label = "held-out benchmark slice"
else:
    fleet_scored = active_scored.copy()
    fleet_label = "current fleet"

st.markdown(
    '<div class="nexgen-topbar">'
    '<div class="nexgen-logo"><div class="nexgen-mark"></div>'
    '<div><div class="nexgen-name">NEXGEN</div><div class="nexgen-sub">Industrial reliability systems / condition console</div></div></div>'
    f'<div class="nexgen-plant"><span><span class="nexgen-led"></span>MODEL ONLINE · {artifact["model_name"].upper()}</span>'
    '<span class="nexgen-benchmark">AI4I BENCHMARK / SYNTHETIC DATA</span></div>'
    "</div>",
    unsafe_allow_html=True,
)

station_cols = st.columns(5)
for col, station in zip(station_cols, PAGES, strict=False):
    with col:
        active = st.session_state["nexgen_page"] == station
        if st.button(station, key=f"station_{station}", type="primary" if active else "secondary", use_container_width=True):
            st.session_state["nexgen_page"] = station
            st.rerun()
st.markdown('<div class="nexgen-stations"></div>', unsafe_allow_html=True)
page = st.session_state["nexgen_page"]

st.markdown(
    f'<div class="nexgen-note"><strong>Data status:</strong> {active_source} · '
    f"{len(active_data):,} records · validated {active_report.get('removed_total', 0):,} excluded rows. "
    "AI4I is a public synthetic benchmark, not live factory telemetry.</div>",
    unsafe_allow_html=True,
)


def fleet_summary(scored: pd.DataFrame) -> dict:
    if scored.empty:
        return {
            "assets": 0,
            "mean_health": 0.0,
            "critical": 0,
            "high": 0,
            "watch": 0,
            "healthy": 0,
            "anomalies": 0,
            "recorded_failures": 0,
        }
    return {
        "assets": int(len(scored)),
        "mean_health": float(scored["HealthScore"].mean()),
        "critical": int((scored["RiskLevel"] == "Critical predicted risk").sum()),
        "high": int((scored["RiskLevel"] == "High predicted risk").sum()),
        "watch": int((scored["RiskLevel"] == "Watch").sum()),
        "healthy": int((scored["RiskLevel"] == "Healthy").sum()),
        "anomalies": int((scored["AnomalyScore"] >= 0.75).sum()),
        "recorded_failures": int(scored["machine_failure"].sum()) if "machine_failure" in scored.columns else 0,
    }


def control_center() -> None:
    summary = fleet_summary(fleet_scored)
    metrics = artifact["metrics"]
    st.markdown(
        '<div class="nexgen-hero">'
        '<div class="tag">Condition monitoring / asset reliability</div>'
        "<h1>Turn equipment signals into inspection priorities, not guesswork.</h1>"
        "<p>A calibrated failure-risk model, an independent anomaly check and transparent rule-based maintenance "
        "guidance — operating on a held-out slice of the public AI4I 2020 benchmark.</p>"
        f'<div class="nexgen-hero-meta"><span>Fleet slice <strong>{summary["assets"]:,}</strong></span>'
        f'<span>Mean health <strong>{summary["mean_health"]:.1f}</strong></span>'
        f'<span>Test PR-AUC <strong>{metrics["pr_auc"]:.3f}</strong></span>'
        f'<span>Threshold <strong>{artifact["threshold"]:.0%}</strong></span></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="nexgen-disclaimer"><strong>Decision support only.</strong> Predicted equipment risk is not an '
        "actual failure or a maintenance diagnosis. The dataset is a synthetic UCI benchmark; validate the model on "
        "your own asset history before operational use.</div>",
        unsafe_allow_html=True,
    )

    cards = st.columns(5)
    values = [
        ("Assets assessed", f"{summary['assets']:,}", fleet_label, AMBER),
        ("Mean health", f"{summary['mean_health']:.1f}", "0–100 defined score", GREEN),
        ("Critical predicted", f"{summary['critical']:,}", "Immediate review band", RED),
        ("High predicted", f"{summary['high']:,}", "Elevated risk band", "#F97316"),
        ("Anomaly reviews", f"{summary['anomalies']:,}", "Isolation Forest ≥ 0.75", STEEL),
    ]
    for col, data in zip(cards, values, strict=False):
        with col:
            st.markdown(kpi_card(*data), unsafe_allow_html=True)

    section_title(
        "Fleet condition map",
        "Health and failure-risk views are model estimates. Recorded failures appear only as a separate evaluation reference.",
    )
    left, right = st.columns(2)
    with left:
        fig = go.Figure(
            go.Histogram(
                x=fleet_scored["HealthScore"],
                nbinsx=40,
                marker_color=AMBER,
                opacity=0.82,
                hovertemplate="Health %{x:.0f}<br>%{y} assets<extra></extra>",
            )
        )
        fig.add_vline(x=40, line=dict(color=RED, width=1.1, dash="dot"))
        fig.add_vline(x=60, line=dict(color="#F97316", width=1.1, dash="dot"))
        fig.add_vline(x=80, line=dict(color=AMBER, width=1.1, dash="dot"))
        fig = chart_style(fig, 320)
        fig.update_layout(xaxis_title="Equipment health score", yaxis_title="Assets", bargap=0.03)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        plot = fleet_scored.copy()
        colors = plot["RiskLevel"].map(lambda x: risk_color(x))
        fig = go.Figure(
            go.Scatter(
                x=plot["FailureProbability"],
                y=plot["HealthScore"],
                mode="markers",
                marker=dict(color=colors, size=5, opacity=0.62, line=dict(width=0)),
                text=plot["udi"],
                customdata=np.stack([plot["RiskLevel"], plot["type"]], axis=1),
                hovertemplate="UDI %{text}<br>Probability %{x:.2%}<br>Health %{y:.1f}<br>%{customdata[0]} · type %{customdata[1]}<extra></extra>",
            )
        )
        fig.add_vline(x=artifact["threshold"], line=dict(color=RED, width=1.1, dash="dot"))
        fig = chart_style(fig, 320)
        fig.update_layout(xaxis_title="Calibrated failure probability", yaxis_title="Health score")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    section_title("Operating envelope", "Torque and rotational speed from the selected fleet slice, coloured by predicted risk band.")
    envelope = fleet_scored.copy()
    fig = go.Figure()
    for level in ["Healthy", "Watch", "High predicted risk", "Critical predicted risk"]:
        subset = envelope[envelope["RiskLevel"] == level]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["rotational_speed_rpm"],
                y=subset["torque_nm"],
                mode="markers",
                name=level,
                marker=dict(color=risk_color(level), size=6, opacity=0.7),
                customdata=subset["udi"],
                hovertemplate="UDI %{customdata}<br>%{x:,.0f} rpm<br>%{y:.1f} Nm<extra></extra>",
            )
        )
    fig = chart_style(fig, 380, legend=True)
    fig.update_layout(xaxis_title="Rotational speed (rpm)", yaxis_title="Torque (Nm)")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    section_title("Priority equipment", "Lowest health scores in the selected fleet slice, with rule-based inspection guidance.")
    priority = fleet_scored.sort_values(["HealthScore", "FailureProbability"]).head(15)[
        [
            "udi",
            "type",
            "air_temperature_k",
            "process_temperature_k",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
            "FailureProbability",
            "HealthScore",
            "RiskLevel",
        ]
    ].copy()
    st.dataframe(
        priority,
        hide_index=True,
        use_container_width=True,
        height=350,
        column_config={
            "FailureProbability": st.column_config.ProgressColumn(
                "Failure probability", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "HealthScore": st.column_config.ProgressColumn("Health", min_value=0, max_value=100, format="%.1f"),
        },
    )

    section_title("Model validation", "Held-out test partition; no target or failure-mode fields entered the feature set.")
    metric_cols = st.columns(5)
    metric_values = [
        ("Precision", f"{metrics['precision']:.3f}", "Selected operating point", GREEN),
        ("Recall", f"{metrics['recall']:.3f}", f"{metrics['false_negative']} missed failures", AMBER),
        ("F1 score", f"{metrics['f1']:.3f}", "Held-out test", AMBER),
        ("ROC-AUC", f"{metrics['roc_auc']:.3f}", "Discrimination", STEEL),
        ("PR-AUC", f"{metrics['pr_auc']:.3f}", "Failure-class focus", AMBER),
    ]
    for col, data in zip(metric_cols, metric_values, strict=False):
        with col:
            st.markdown(kpi_card(*data), unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        section_title("Confusion matrix", f"Test rows: {metrics['support']:,} · threshold {artifact['threshold']:.1%}")
        cm = np.array(
            [
                [metrics["true_negative"], metrics["false_positive"]],
                [metrics["false_negative"], metrics["true_positive"]],
            ]
        )
        fig = go.Figure(
            go.Heatmap(
                z=cm,
                x=["Predicted healthy", "Predicted failure risk"],
                y=["Recorded healthy", "Recorded failure"],
                text=cm,
                texttemplate="%{text:,}",
                textfont=dict(size=15),
                colorscale=[[0, "#1F1F1F"], [0.5, "#57534E"], [1, AMBER]],
                showscale=False,
                hovertemplate="%{y}<br>%{x}: %{z:,}<extra></extra>",
            )
        )
        fig = chart_style(fig, 310)
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        section_title("Precision–recall curve", "The selected random forest compared with the XGBoost candidate on the same test partition.")
        evaluation = artifact["evaluation"]
        selected_curve = pr_curve(evaluation["y_test"], evaluation["selected_test_scores"])
        other_curve = pr_curve(evaluation["y_test"], evaluation["xgb_test_scores"] if artifact["model_name"] == "Random Forest" else evaluation["rf_test_scores"])
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=other_curve["recall"],
                y=other_curve["precision"],
                mode="lines",
                name="XGBoost" if artifact["model_name"] == "Random Forest" else "Random Forest",
                line=dict(color=STEEL, width=1.7),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=selected_curve["recall"],
                y=selected_curve["precision"],
                mode="lines",
                name=f"Selected · {artifact['model_name']}",
                line=dict(color=AMBER, width=2.7),
                fill="tozeroy",
                fillcolor="rgba(245,158,11,.06)",
            )
        )
        fig = chart_style(fig, 310, legend=True)
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, 1.03], xaxis_range=[0, 1.02])
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    left, right = st.columns([1.2, 1])
    with left:
        section_title("Candidate scorecard", "Model selection uses validation PR-AUC; the test column is held out until selection.")
        rows = []
        for name, result in artifact["comparison"].items():
            rows.append(
                {
                    "Candidate": name,
                    "Validation PR-AUC": f"{result['validation']['pr_auc']:.4f}",
                    "Validation F1": f"{result['validation']['f1']:.4f}",
                    "Test PR-AUC": f"{result['test_pr_auc']:.4f}",
                    "Test recall": f"{result['test_at_selected_threshold']['recall']:.4f}",
                    "Status": "Selected" if name == artifact["model_name"] else "Compared",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(
            f"Recorded failures in this fleet slice: {summary['recorded_failures']}. This count is shown only as an "
            "evaluation reference and is never used by live prediction."
        )
    with right:
        section_title("Validation limitation", "AI4I 2020 contains no genuine timestamps.")
        st.markdown(
            '<div class="nexgen-note">A chronological split is impossible without timestamps. NEXGEN uses a fixed '
            "stratified 60/20/20 holdout, fits preprocessing only on training records and excludes the five "
            "failure-mode labels from features. Rolling sensor windows are enabled only for uploads with genuine "
            "timestamps. This weakens claims about deployment on a different machine or operating regime.</div>",
            unsafe_allow_html=True,
        )


def equipment_monitor() -> None:
    page_intro(
        "ASSET WORKBENCH",
        "Equipment Monitor",
        "Inspect a single asset, edit its sensor state and see how the calibrated model, anomaly detector and "
        "engineering rules classify its condition.",
    )
    default_row = active_scored.sort_values("HealthScore").iloc[0]
    udi_min, udi_max = int(active_scored["udi"].min()), int(active_scored["udi"].max())
    st.markdown(
        f'<div class="nexgen-note">The monitor applies the model to the active dataset. '
        f"{'Predictions on benchmark records used during model development are illustrative; ' if held_out_source else ''}"
        "the validation metrics elsewhere come from the held-out test partition.</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1, 2.2])
    with left:
        udi = st.number_input(
            "Equipment UDI",
            min_value=udi_min,
            max_value=udi_max,
            value=int(default_row["udi"]),
            step=1,
            help="UDI is the benchmark record identifier.",
        )
    row_match = active_scored[active_scored["udi"] == udi]
    if row_match.empty:
        st.warning("No equipment record has that UDI in the active dataset.")
        return
    row = row_match.iloc[0]
    with right:
        st.caption(
            f"Type {row['type']} · product {row.get('product_id', '—')} · "
            f"{'recorded failure' if row.get('machine_failure', 0) == 1 else 'recorded healthy'} in the source labels "
            "(evaluation only)"
        )

    with st.form("equipment_assessment_form"):
        cols = st.columns(6)
        with cols[0]:
            asset_type = st.selectbox("Quality class", ["L", "M", "H"], index=["L", "M", "H"].index(row["type"]), key=f"eq_type_{udi}")
        fields = [
            ("air_temperature_k", "Air temp (K)", 200.0, 500.0, 0.1),
            ("process_temperature_k", "Process temp (K)", 200.0, 500.0, 0.1),
            ("rotational_speed_rpm", "Speed (rpm)", 0.0, 20_000.0, 1.0),
            ("torque_nm", "Torque (Nm)", 0.0, 1_000.0, 0.1),
            ("tool_wear_min", "Tool wear (min)", 0.0, 2_000.0, 1.0),
        ]
        inputs: dict[str, float] = {}
        for col, (feature, label, low, high, step) in zip(cols[1:], fields, strict=False):
            with col:
                inputs[feature] = st.number_input(
                    label,
                    min_value=low,
                    max_value=high,
                    value=float(row[feature]),
                    step=step,
                    key=f"eq_{feature}_{udi}",
                )
        assess = st.form_submit_button("Assess current condition")

    result = None
    if assess:
        try:
            payload = pd.DataFrame(
                [
                    {
                        "udi": udi,
                        "type": asset_type,
                        "product_id": row.get("product_id", "Unspecified"),
                        **inputs,
                    }
                ]
            )
            result = score_equipment(artifact, payload, threshold=artifact["threshold"]).iloc[0]
            result["udi"] = udi
            st.session_state["nexgen_inspection"] = result.to_dict()
        except IndustrialDataError as exc:
            st.error(str(exc))
        except Exception:
            st.error("The condition could not be assessed. Check that every sensor field is numeric and valid.")
    stored = st.session_state.get("nexgen_inspection")
    if result is None and stored and int(stored.get("udi", -1)) == udi:
        result = pd.Series(stored)

    display = result if result is not None else row
    color = risk_color(display["RiskLevel"])
    status_note = "Edited scenario" if result is not None else "Recorded sensor state"
    left, right = st.columns([1, 1.65])
    with left:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=float(display["HealthScore"]),
                number={"font": {"color": color, "size": 40, "family": "Rajdhani"}, "suffix": "/100"},
                title={"text": "Equipment health score", "font": {"color": MUTED, "size": 10}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"color": MUTED, "size": 8}},
                    "bar": {"color": color, "thickness": 0.18},
                    "bgcolor": SURFACE_2,
                    "bordercolor": BORDER,
                    "steps": [
                        {"range": [0, 40], "color": "rgba(220,38,38,.15)"},
                        {"range": [40, 60], "color": "rgba(249,115,22,.13)"},
                        {"range": [60, 80], "color": "rgba(245,158,11,.11)"},
                        {"range": [80, 100], "color": "rgba(34,197,94,.11)"},
                    ],
                },
            )
        )
        fig.update_layout(
            height=240,
            margin=dict(l=20, r=20, t=42, b=6),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Roboto", color=TEXT),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            f'<div style="border:1px solid {color};padding:.7rem .8rem">'
            f'<div class="nexgen-code" style="color:{color}">{display["RiskLevel"]}</div>'
            f"<div style='color:{TEXT};font-size:.8rem;margin-top:.25rem'>Failure probability "
            f"<strong style='color:{color}'>{display['FailureProbability']:.2%}</strong> · anomaly score "
            f"<strong>{display['AnomalyScore']:.2f}</strong></div>"
            f"<div style='color:{MUTED};font-size:.7rem;margin-top:.3rem'>{status_note}. Not a confirmed failure.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    with right:
        section_title("Inspection guidance", "Transparent rules applied to the current sensor values.")
        actions = equipment_recommendations(display)
        for action in actions:
            st.markdown(f'<div class="nexgen-guidance">{action}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="nexgen-note"><strong>Health definition:</strong> '
            "100 × [1 − 0.60 × failure probability − 0.25 × anomaly score − 0.15 × sensor-condition penalty]. "
            "The sensor penalty averages thermal-gap, tool-wear, mechanical-power and overstrain indicators. "
            "The score is a planning aid, not a certified maintenance standard.</div>",
            unsafe_allow_html=True,
        )

    section_title("Sensor position against the active fleet", "Percentile ranks are calculated from the current dataset.")
    sensor_rows = []
    for feature in ["air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]:
        fleet_values = active_data[feature].dropna()
        percentile = float((fleet_values <= float(display[feature])).mean() * 100)
        sensor_rows.append(
            {
                "Sensor": SENSOR_LABELS[feature],
                "Current": float(display[feature]),
                "Fleet median": float(fleet_values.median()),
                "Percentile": f"{percentile:.0f}",
            }
        )
    st.dataframe(pd.DataFrame(sensor_rows), hide_index=True, use_container_width=True)
    st.caption(
        "The model uses static engineered features: thermal differential, mechanical power, torque × wear, thermal "
        "stress and torque/speed ratio. Rolling-window features are not used here because the bundled benchmark has "
        "no genuine timestamps."
    )


def sensor_intelligence() -> None:
    page_intro(
        "SENSOR ANALYTICS",
        "Sensor Intelligence",
        "Explore real sensor relationships, compare condition bands and load a compatible industrial CSV with genuine "
        "timestamps for chronological rolling analysis.",
    )
    with st.expander("Load industrial sensor data", expanded=False):
        st.caption(
            "Required: Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], "
            "Tool wear [min]. Machine failure is optional. Add timestamp (and optionally equipment_id) for rolling "
            "windows."
        )
        uploaded = st.file_uploader("Sensor CSV", type=["csv"], key="nexgen_sensor_upload")
        c1, c2 = st.columns([1, 1])
        with c1:
            use_upload = st.button("Validate and use file", use_container_width=True)
        with c2:
            reset = st.button("Restore AI4I benchmark", use_container_width=True)
        if use_upload:
            try:
                with st.spinner("Validating sensor records..."):
                    data, report = read_sensor_csv(uploaded, require_label=False)
                st.session_state["nexgen_data"] = data
                st.session_state["nexgen_report"] = report
                st.session_state["nexgen_source"] = f"Uploaded sensor file · {uploaded.name}"
                st.session_state.pop("nexgen_batch", None)
                st.session_state.pop("nexgen_inspection", None)
                st.rerun()
            except IndustrialDataError as exc:
                st.error(str(exc))
            except Exception:
                st.error("The sensor file could not be loaded. Check its columns and numeric formats.")
        if reset:
            st.session_state["nexgen_data"] = benchmark_data
            st.session_state["nexgen_report"] = benchmark_report
            st.session_state["nexgen_source"] = "UCI AI4I 2020 benchmark"
            st.session_state.pop("nexgen_batch", None)
            st.session_state.pop("nexgen_inspection", None)
            st.rerun()

    scored = active_scored.copy()
    if "machine_failure" in scored.columns:
        scored["Condition group"] = np.where(scored["machine_failure"] == 1, "Recorded failure", "Recorded healthy")
        group_note = "Grouped by recorded failure labels (evaluation only)."
    else:
        scored["Condition group"] = scored["RiskLevel"]
        group_note = "No labels supplied; grouped by predicted risk band."
    tabs = st.tabs(["Sensor distributions", "Operating relationships", "Chronological view"])

    with tabs[0]:
        st.caption(group_note)
        sensor = st.selectbox("Sensor", list(SENSOR_LABELS.keys()), format_func=lambda x: SENSOR_LABELS[x], key="sensor_dist")
        fig = go.Figure()
        for group, color in [
            ("Recorded healthy", GREEN),
            ("Recorded failure", RED),
            ("Healthy", GREEN),
            ("Watch", AMBER),
            ("High predicted risk", "#F97316"),
            ("Critical predicted risk", RED),
        ]:
            subset = scored[scored["Condition group"] == group]
            if subset.empty:
                continue
            fig.add_trace(
                go.Box(
                    y=subset[sensor],
                    name=group,
                    marker_color=color,
                    boxpoints="outliers",
                    line=dict(width=1.1),
                )
            )
        fig = chart_style(fig, 380, legend=False)
        fig.update_layout(yaxis_title=SENSOR_LABELS[sensor], xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        summary = (
            scored.groupby("Condition group")[list(SENSOR_LABELS.keys())]
            .agg(["count", "median"])
            .round(2)
        )
        st.dataframe(summary, use_container_width=True)

    with tabs[1]:
        st.caption("Actual sensor relationships in the active dataset. Colour reflects recorded labels when present, otherwise predicted risk.")
        fig = go.Figure()
        for group, color in [
            ("Recorded healthy", GREEN),
            ("Recorded failure", RED),
            ("Healthy", GREEN),
            ("Watch", AMBER),
            ("High predicted risk", "#F97316"),
            ("Critical predicted risk", RED),
        ]:
            subset = scored[scored["Condition group"] == group]
            if subset.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=subset["rotational_speed_rpm"],
                    y=subset["torque_nm"],
                    mode="markers",
                    name=group,
                    marker=dict(color=color, size=5, opacity=0.55),
                    customdata=np.stack([subset["udi"], subset["tool_wear_min"]], axis=1),
                    hovertemplate="UDI %{customdata[0]}<br>%{x:.0f} rpm<br>%{y:.1f} Nm<br>wear %{customdata[1]:.0f} min<extra></extra>",
                )
            )
        fig = chart_style(fig, 400, legend=True)
        fig.update_layout(xaxis_title="Rotational speed (rpm)", yaxis_title="Torque (Nm)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        numeric = [
            "air_temperature_k",
            "process_temperature_k",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
            "temperature_delta_k",
            "mechanical_power_w",
            "torque_wear_index",
        ]
        correlation = scored[numeric].corr().round(2)
        fig = go.Figure(
            go.Heatmap(
                z=correlation.values,
                x=[SENSOR_LABELS.get(c, c.replace("_", " ").title()) for c in correlation.columns],
                y=[SENSOR_LABELS.get(c, c.replace("_", " ").title()) for c in correlation.index],
                colorscale=[[0, "#450A0A"], [0.5, "#1F1F1F"], [1, AMBER]],
                zmin=-1,
                zmax=1,
                colorbar=dict(thickness=9),
                hovertemplate="%{y} / %{x}<br>r = %{z}<extra></extra>",
            )
        )
        fig = chart_style(fig, 430)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Correlation describes association, not causation or a failure mechanism.")

    with tabs[2]:
        if "timestamp" not in active_data.columns or active_data["timestamp"].isna().all():
            st.markdown(
                '<div class="nexgen-note">This dataset has no genuine timestamp. UDI is a record identifier, not '
                "elapsed operating time, so NEXGEN does not draw a historical trend or fabricate chronological "
                "rolling features. Upload a sensor extract with a timestamp column to enable the chronological view.</div>",
                unsafe_allow_html=True,
            )
        else:
            timestamped, rolling_cols = add_rolling_features(active_data.sort_values("timestamp"))
            sensor = st.selectbox(
                "Sensor for chronological trend",
                list(SENSOR_LABELS.keys()),
                format_func=lambda x: SENSOR_LABELS[x],
                key="sensor_time",
            )
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=timestamped["timestamp"],
                    y=timestamped[sensor],
                    mode="lines",
                    name="Observed",
                    line=dict(color=STEEL, width=1),
                    opacity=0.65,
                )
            )
            rolling_col = f"{sensor}_rolling_mean_5"
            if rolling_col in timestamped.columns:
                fig.add_trace(
                    go.Scatter(
                        x=timestamped["timestamp"],
                        y=timestamped[rolling_col],
                        mode="lines",
                        name="5-record rolling mean",
                        line=dict(color=AMBER, width=2.2),
                    )
                )
            fig = chart_style(fig, 400, legend=True)
            fig.update_layout(xaxis_title="Timestamp", yaxis_title=SENSOR_LABELS[sensor])
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                f"Rolling features computed: {len(rolling_cols)}. They are available for sensor analysis; the deployed "
                "model was trained on the timestamp-free AI4I benchmark and therefore uses static engineered features only."
            )


def failure_prediction() -> None:
    page_intro(
        "BATCH ASSESSMENT",
        "Failure Prediction",
        "Score a fleet extract, rank assets by estimated failure risk and export condition results for maintenance planning.",
    )
    left, right = st.columns([1, 1])
    with left:
        section_title("Assess current fleet", f"{len(active_data):,} active records · {active_source}")
        st.markdown(
            '<div class="nexgen-note">The active fleet may include records used during model development. '
            "For a clean demonstration of generalisation, use the held-out benchmark slice.</div>",
            unsafe_allow_html=True,
        )
        if st.button("Score active fleet", use_container_width=True):
            st.session_state["nexgen_batch"] = {
                "data": active_scored.copy(),
                "source": f"Active fleet · {active_source}",
            }
    with right:
        section_title("Upload equipment extract", "Sensor columns are required; the failure label is optional.")
        batch_file = st.file_uploader("Equipment CSV", type=["csv"], key="nexgen_batch_upload")
        if st.button("Validate and score upload", use_container_width=True):
            try:
                with st.spinner("Validating and scoring equipment..."):
                    data, report = read_sensor_csv(batch_file, require_label=False)
                    scored_batch = score_equipment(artifact, data, threshold=artifact["threshold"])
                st.session_state["nexgen_batch"] = {
                    "data": scored_batch,
                    "source": f"Uploaded extract · {getattr(batch_file, 'name', 'sensor.csv')}",
                    "report": report,
                }
            except IndustrialDataError as exc:
                st.error(str(exc))
            except Exception:
                st.error("The equipment extract could not be scored. Confirm the sensor columns and numeric values.")

    if held_out_source:
        st.caption(f"A clean benchmark slice is already available from the {fleet_label} in the control center.")
        if st.button("Load held-out benchmark batch", use_container_width=False):
            st.session_state["nexgen_batch"] = {
                "data": fleet_scored.copy(),
                "source": "Held-out benchmark slice",
            }

    batch = st.session_state.get("nexgen_batch")
    if not batch:
        st.markdown(
            '<div class="nexgen-disclaimer">Nothing has been scored yet. Choose a fleet or upload an extract above.</div>',
            unsafe_allow_html=True,
        )
        return
    scored = batch["data"].copy()
    summary = fleet_summary(scored)
    st.markdown('<div class="nexgen-divider"></div>', unsafe_allow_html=True)
    st.caption(f"Scored dataset: {batch['source']} · {len(scored):,} records · threshold {artifact['threshold']:.1%}")
    cards = st.columns(5)
    values = [
        ("Records assessed", f"{summary['assets']:,}", batch["source"], AMBER),
        ("Critical predicted", f"{summary['critical']:,}", "Immediate review", RED),
        ("High predicted", f"{summary['high']:,}", "Elevated review", "#F97316"),
        ("Mean health", f"{summary['mean_health']:.1f}", "Defined 0–100 score", GREEN),
        ("Anomaly reviews", f"{summary['anomalies']:,}", "Independent detector", STEEL),
    ]
    for col, data in zip(cards, values, strict=False):
        with col:
            st.markdown(kpi_card(*data), unsafe_allow_html=True)
    if "machine_failure" in scored.columns:
        st.caption(
            f"Recorded failures in batch: {summary['recorded_failures']:,}. The label is shown for evaluation only and is not used for scoring."
        )

    section_title("Priority maintenance queue", "Sorted by health score then failure probability.")
    queue = scored.sort_values(["HealthScore", "FailureProbability"]).head(500)
    st.dataframe(
        queue[
            [
                "udi",
                "type",
                "rotational_speed_rpm",
                "torque_nm",
                "tool_wear_min",
                "FailureProbability",
                "AnomalyScore",
                "HealthScore",
                "RiskLevel",
                "Recommendation",
            ]
        ],
        hide_index=True,
        use_container_width=True,
        height=390,
        column_config={
            "FailureProbability": st.column_config.ProgressColumn("Failure probability", min_value=0.0, max_value=1.0, format="%.3f"),
            "AnomalyScore": st.column_config.NumberColumn("Anomaly", format="%.3f"),
            "HealthScore": st.column_config.ProgressColumn("Health", min_value=0, max_value=100, format="%.1f"),
        },
    )
    st.download_button(
        "Download equipment assessment (CSV)",
        data=equipment_csv(scored.sort_values(["HealthScore", "FailureProbability"])),
        file_name="nexgen_equipment_assessment.csv",
        mime="text/csv",
    )
    st.caption(
        "Risk bands use the operating threshold and health score. They prioritize inspection; they do not confirm a "
        "machine failure. Domain shift is possible when an uploaded fleet differs from the AI4I benchmark."
    )


def maintenance_reports() -> None:
    page_intro(
        "REPORTING",
        "Maintenance Reports",
        "Generate a condition report from the current assessment, including honest holdout metrics, priority assets "
        "and maintenance guidance.",
    )
    batch = st.session_state.get("nexgen_batch")
    if batch:
        scored = batch["data"].copy()
        source_label = batch["source"]
    elif held_out_source:
        scored = fleet_scored.copy()
        source_label = "Held-out benchmark slice"
    else:
        scored = active_scored.copy()
        source_label = f"Active fleet · {active_source}"
    summary = fleet_summary(scored)
    metrics = artifact["metrics"]
    top_assets = scored.sort_values(["HealthScore", "FailureProbability"]).head(20)

    left, right = st.columns([1.15, 1])
    with left:
        section_title("Report specification", "The PDF is built from the current assessment and saved model metrics.")
        spec = pd.DataFrame(
            [
                ("Dataset", source_label),
                ("Records assessed", f"{len(scored):,}"),
                ("Model", artifact["model_name"]),
                ("Operating threshold", f"{artifact['threshold']:.2%}"),
                ("Critical predicted", f"{summary['critical']:,}"),
                ("High predicted", f"{summary['high']:,}"),
                ("Mean health", f"{summary['mean_health']:.1f}"),
                ("Test PR-AUC", f"{metrics['pr_auc']:.4f}"),
            ],
            columns=["Attribute", "Value"],
        )
        st.dataframe(spec, hide_index=True, use_container_width=True)
        if st.button("Generate maintenance report (PDF)", use_container_width=False):
            try:
                with st.spinner("Building maintenance report..."):
                    pdf = build_pdf_report(
                        metrics=metrics,
                        comparison=artifact["comparison"],
                        summary=summary,
                        top_assets=top_assets,
                        threshold=artifact["threshold"],
                        model_name=artifact["model_name"],
                        row_count=len(scored),
                    )
                signature = hashlib.sha1(
                    f"{source_label}|{len(scored)}|{summary['mean_health']:.4f}|{scored['FailureProbability'].sum():.6f}".encode()
                ).hexdigest()
                st.session_state["nexgen_pdf"] = pdf
                st.session_state["nexgen_pdf_signature"] = signature
            except Exception:
                st.error("The maintenance report could not be generated. Reload the assessment and try again.")
        signature = hashlib.sha1(
            f"{source_label}|{len(scored)}|{summary['mean_health']:.4f}|{scored['FailureProbability'].sum():.6f}".encode()
        ).hexdigest()
        if st.session_state.get("nexgen_pdf") and st.session_state.get("nexgen_pdf_signature") == signature:
            st.download_button(
                "Download maintenance report (PDF)",
                data=st.session_state["nexgen_pdf"],
                file_name="nexgen_maintenance_report.pdf",
                mime="application/pdf",
                use_container_width=False,
            )
        elif st.session_state.get("nexgen_pdf"):
            st.info("The assessment changed. Generate the report again to match the current fleet.")
    with right:
        section_title("Equipment data export", "All scored assets, health scores, risk bands and recommendations.")
        st.download_button(
            "Download equipment assessment (CSV)",
            data=equipment_csv(scored.sort_values(["HealthScore", "FailureProbability"])),
            file_name="nexgen_equipment_assessment.csv",
            mime="text/csv",
            use_container_width=False,
        )
        st.markdown(
            '<div class="nexgen-disclaimer"><strong>Dataset disclosure.</strong> AI4I 2020 is a publicly released '
            "synthetic predictive-maintenance benchmark. It is not live factory data. Model metrics describe this "
            "benchmark and do not guarantee performance on another machine, sensor set or operating regime.</div>",
            unsafe_allow_html=True,
        )

    section_title("Report preview", "Headline values included in the exported document.")
    cards = st.columns(5)
    values = [
        ("Precision", f"{metrics['precision']:.3f}", "Held-out test", GREEN),
        ("Recall", f"{metrics['recall']:.3f}", "Held-out test", AMBER),
        ("F1", f"{metrics['f1']:.3f}", "Held-out test", AMBER),
        ("PR-AUC", f"{metrics['pr_auc']:.3f}", "Held-out test", STEEL),
        ("Records", f"{len(scored):,}", source_label, AMBER),
    ]
    for col, data in zip(cards, values, strict=False):
        with col:
            st.markdown(kpi_card(*data), unsafe_allow_html=True)
    st.dataframe(
        top_assets[["udi", "type", "FailureProbability", "HealthScore", "RiskLevel", "Recommendation"]],
        hide_index=True,
        use_container_width=True,
        height=320,
        column_config={
            "FailureProbability": st.column_config.ProgressColumn("Failure probability", min_value=0.0, max_value=1.0, format="%.3f"),
            "HealthScore": st.column_config.ProgressColumn("Health", min_value=0, max_value=100, format="%.1f"),
        },
    )
    st.caption(
        "Source: UCI AI4I 2020 Predictive Maintenance Dataset (DOI 10.24432/C5HS5C, CC BY 4.0), a synthetic benchmark "
        "introduced by S. Matzka. Predictions and health scores are planning aids, not certified equipment diagnoses."
    )


try:
    if page == "Industrial Control Center":
        control_center()
    elif page == "Equipment Monitor":
        equipment_monitor()
    elif page == "Sensor Intelligence":
        sensor_intelligence()
    elif page == "Failure Prediction":
        failure_prediction()
    elif page == "Maintenance Reports":
        maintenance_reports()
except IndustrialDataError as exc:
    st.error(str(exc))
except Exception:
    if os.getenv("NEXGEN_DEBUG"):
        raise
    st.error("This station could not complete the request. The console is still running; adjust the input or retry.")
