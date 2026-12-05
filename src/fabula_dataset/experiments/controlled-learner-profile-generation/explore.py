"""Streamlit view for opening generated CSVs and inspecting their distributions."""

import json
from pathlib import Path

import streamlit as st

import analysis

OUTPUT_DIR = Path("output")
FROM_OUTPUT = "From output/"
UPLOAD = "Upload a file"


def choose_source() -> tuple[str, dict | None] | None:
    """Returns (csv text, run metadata or None) for the file the user picked."""
    source = st.radio("Source", [FROM_OUTPUT, UPLOAD], horizontal=True)

    if source == FROM_OUTPUT:
        files = sorted(
            OUTPUT_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if not files:
            st.info("No CSV files in output/ yet.")
            return None
        path = st.selectbox("CSV file (newest first)", files, format_func=lambda p: p.name)
        sidecar = path.with_suffix(".json")
        meta = sidecar.read_text(encoding="utf-8") if sidecar.exists() else None
        text = path.read_text(encoding="utf-8")
    else:
        csv_file = st.file_uploader("CSV file", type="csv")
        meta_file = st.file_uploader("Matching constraints .json (optional)", type="json")
        if not csv_file:
            return None
        text = csv_file.getvalue().decode("utf-8-sig")
        meta = meta_file.getvalue().decode("utf-8-sig") if meta_file else None

    return text, json.loads(meta) if meta else None


def bar_chart(profiles: list[dict], field: str) -> None:
    counts = analysis.distribution(profiles, field)
    if len(counts) > 25:
        st.caption(f"Showing the 25 most common of {len(counts)} values.")
        counts = counts.head(25)
    st.bar_chart(counts, x="value", y="count", horizontal=True, sort="-count")


def render() -> None:
    try:
        chosen = choose_source()
        if not chosen:
            return
        text, meta = chosen
        profiles = analysis.parse_profiles(text)
    except (ValueError, OSError) as e:
        st.error(f"Could not open this file: {e}")
        return

    if not profiles:
        st.warning("This CSV has no profiles.")
        return

    constraints = (meta or {}).get("constraints", {})
    rejected = (meta or {}).get("rejectedProfiles")
    controlled = analysis.controlled_values(constraints)

    total_col, names_col, controlled_col, rejected_col = st.columns(4)
    total_col.metric("Profiles", len(profiles))
    names_col.metric("Unique names", len({p["name"].strip().casefold() for p in profiles}))
    controlled_col.metric("Controlled fields", len(controlled) if meta else "?")
    rejected_col.metric("Rejected", "?" if rejected is None else len(rejected))

    with st.expander("Profiles table"):
        st.dataframe(analysis.read_csv(text))

    st.write("##### Controlled")
    if meta is None:
        st.info("No constraints file for this CSV, so every field is shown as LLM-decided.")
    elif not controlled:
        st.info("Nothing was controlled in this run.")
    elif rejected is None:
        st.info("This run did not record rejected profiles, so compliance is unknown.")
        st.dataframe(
            [{"field": f, "requested": v} for f, v in controlled.items()],
            hide_index=True,
        )
    else:
        st.caption(
            "Requested value against everything the LLM returned in valid responses, "
            "including rejected profiles."
        )
        st.dataframe(analysis.compliance(profiles, rejected, constraints), hide_index=True)
        field = st.selectbox("What the LLM generated for", list(controlled))
        st.caption(f"Requested: {controlled[field]}")
        bar_chart(profiles + rejected, field)

    st.write("##### LLM-decided")
    free = [f for f in analysis.all_fields() if f not in controlled]
    st.caption("Distributions across the saved (accepted) profiles.")
    st.dataframe(analysis.diversity_summary(profiles, free), hide_index=True)
    field = st.selectbox("Distribution of", free)
    bar_chart(profiles, field)
