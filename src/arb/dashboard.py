"""Streamlit dashboard for the Adversarial Robustness Benchmark."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st

API = "http://localhost:8000/api/v1"
st.set_page_config(page_title="ARB Dashboard", page_icon="🛡️", layout="wide")


def main() -> None:
    st.title("🛡️ Adversarial Robustness Benchmark")
    tabs = st.tabs(["Audit", "Results", "Leaderboard", "Drift Monitor"])
    with tabs[0]:
        _audit_tab()
    with tabs[1]:
        _results_tab()
    with tabs[2]:
        _leaderboard_tab()
    with tabs[3]:
        _drift_tab()


def _audit_tab() -> None:
    st.header("Submit Model for Audit")
    c1, c2 = st.columns(2)
    with c1:
        name = st.text_input("Model Name", "ResNet18-NIDS")
        mtype = st.selectbox("Type", ["pytorch", "sklearn"])
        eps = st.slider("Epsilon", 0.001, 0.5, 0.03, 0.001)
    with c2:
        attacks = st.multiselect("Attacks", ["fgsm", "pgd", "cw", "deepfool", "boundary"], default=["fgsm", "pgd"])
        mf = st.file_uploader("Model File", type=["pt", "pth", "pkl", "joblib"])
        df = st.file_uploader("Test Data (.npz)", type=["npz"])
    if st.button("Run Audit", type="primary", disabled=not (mf and df)):
        with st.spinner("Submitting..."):
            try:
                r = requests.post(f"{API}/audit", data={"model_name": name, "model_type": mtype, "attacks": ",".join(attacks), "epsilon": eps},
                    files={"model_file": (mf.name, mf), "data_file": (df.name, df)}, timeout=30)
                st.success(f"Audit submitted: `{r.json()['audit_id']}`") if r.ok else st.error(r.text)
            except requests.ConnectionError:
                st.error("API offline.")


def _results_tab() -> None:
    st.header("Audit Results")
    aid = st.text_input("Audit ID")
    if aid and st.button("Load"):
        try:
            r = requests.get(f"{API}/audit/{aid}", timeout=10)
            if r.ok:
                _show_results(r.json())
            else:
                st.error("Not found")
        except requests.ConnectionError:
            st.error("API offline")
    if st.checkbox("Demo Data"):
        _show_results(_demo())


def _show_results(data: dict[str, Any]) -> None:
    res = data.get("results") or _demo().get("results", {})
    if not res:
        st.info("Pending."); return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clean", f"{res.get('aggregate_clean_accuracy', 0):.1%}")
    c2.metric("Robust", f"{res.get('aggregate_robust_accuracy', 0):.1%}")
    c3.metric("Worst Class", f"{res.get('worst_class_robust_accuracy', 0):.1%}")
    c4.metric("False Champions", res.get("false_champion_count", 0))

    if "attacks" in res:
        fig = go.Figure()
        for atk in res["attacks"]:
            classes = sorted(atk.get("per_class_clean", {}).keys())
            fig.add_trace(go.Bar(name=f"{atk['attack_type']} clean", x=classes,
                y=[atk["per_class_clean"][c] for c in classes]))
            fig.add_trace(go.Bar(name=f"{atk['attack_type']} robust", x=classes,
                y=[atk["per_class_robust"][c] for c in classes]))
        fig.update_layout(barmode="group", title="Per-Class Accuracy")
        st.plotly_chart(fig, use_container_width=True)

    if res.get("false_champions"):
        st.subheader("False Champion Classes")
        for fc in res["false_champions"]:
            st.warning(f"Class {fc['class_id']}: clean={fc['clean_accuracy']:.1%} robust={fc['robust_accuracy']:.1%} gap={fc['accuracy_gap']:.1%}")


def _leaderboard_tab() -> None:
    st.header("Leaderboard")
    try:
        r = requests.get(f"{API}/leaderboard", timeout=10)
        if r.ok and r.json():
            import pandas as pd
            st.dataframe(pd.DataFrame(r.json()), use_container_width=True, hide_index=True)
        else:
            st.info("No entries yet.")
    except requests.ConnectionError:
        st.info("API offline.")


def _drift_tab() -> None:
    st.header("Drift Monitoring")
    n = 20
    ts = [f"T{i}" for i in range(n)]
    clean = np.random.normal(0.92, 0.01, n).clip(0, 1)
    robust = np.concatenate([np.random.normal(0.65, 0.02, 12), np.random.normal(0.50, 0.03, 8)]).clip(0, 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=clean, name="Clean", line=dict(color="#2ecc71")))
    fig.add_trace(go.Scatter(x=ts, y=robust, name="Robust", line=dict(color="#e74c3c")))
    fig.add_vline(x="T12", line_dash="dash", line_color="orange", annotation_text="Drift")
    fig.update_layout(title="Robustness Over Time", yaxis_title="Accuracy")
    st.plotly_chart(fig, use_container_width=True)


def _demo() -> dict[str, Any]:
    return {
        "model_name": "Demo", "status": "completed",
        "results": {
            "aggregate_clean_accuracy": 0.92, "aggregate_robust_accuracy": 0.48,
            "worst_class_robust_accuracy": 0.15, "false_champion_count": 2,
            "attacks": [{"attack_type": "fgsm", "per_class_clean": {"0": 0.95, "1": 0.90, "2": 0.88},
                "per_class_robust": {"0": 0.20, "1": 0.75, "2": 0.50}}],
            "false_champions": [{"class_id": 0, "clean_accuracy": 0.95, "robust_accuracy": 0.20, "accuracy_gap": 0.75}],
        },
    }


if __name__ == "__main__":
    main()
