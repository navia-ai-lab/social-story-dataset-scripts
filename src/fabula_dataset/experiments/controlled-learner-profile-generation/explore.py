"""Streamlit view for opening generated CSVs and inspecting their distributions."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import analysis

OUTPUT_DIR = Path("output")
FROM_OUTPUT = "From output/"
UPLOAD = "Upload a file"
MAX_BARS = 10
BAR_HEIGHT = 28
AXIS_ALLOWANCE = 60

REQUESTED_COLOUR = "#f28e2b"
GENERATED_COLOUR = "#4c78a8"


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


# Colours: pale backgrounds with fixed dark text so they read in light and dark themes.
GREEN, AMBER, RED = "#d4edda", "#fff3cd", "#f8d7da"


def paint(colour: str) -> str:
    return f"background-color: {colour}; color: #1f2933"


def share_colour(share: float) -> str:
    """One value dominating a field means little diversity."""
    return paint(RED if share >= 90 else AMBER if share >= 60 else GREEN)


def compliance_colour(percent: float) -> str:
    return paint(GREEN if percent >= 100 else AMBER if percent >= 80 else RED)


def share_badge(share: float) -> str:
    colour = "red" if share >= 90 else "orange" if share >= 60 else "green"
    return f":{colour}-badge[{share:.0f}% top value]"


def bar_chart(
    counts: pd.DataFrame, highlight: bool = False
) -> None:
    """Horizontal bars. With `highlight`, the requested values are drawn in orange."""
    colour = (
        alt.condition(
            alt.datum.requested,
            alt.value(REQUESTED_COLOUR),
            alt.value(GENERATED_COLOUR),
        )
        if highlight
        else alt.value(GENERATED_COLOUR)
    )
    chart = (
        alt.Chart(counts)
        .mark_bar()
        .encode(
            x=alt.X("count:Q", title=None, axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("value:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
            color=colour,
            tooltip=["value", "count"],
        )
        # Streamlit fits the whole chart (axis and padding included) into this height,
        # so leave room for the x axis on top of the bars themselves.
        .properties(height=AXIS_ALLOWANCE + BAR_HEIGHT * len(counts))
    )
    st.altair_chart(chart, width="stretch")


def top_bars(counts: pd.DataFrame) -> pd.DataFrame:
    """The most common values, plus any requested value that would otherwise be cut."""
    rest = counts.iloc[MAX_BARS:]
    return pd.concat([counts.head(MAX_BARS), rest[rest["requested"]]])


def chart_grid(
    fields: list[str],
    profiles: list[dict],
    constraints: dict | None = None,
    columns: int = 2,
) -> None:
    """One bordered chart per field, laid out in a grid."""
    cells = st.columns(columns)
    for i, field in enumerate(fields):
        requested = analysis.requested_items(field, constraints) if constraints else None
        counts = analysis.distribution(profiles, field, requested)
        share = 100 * counts["count"].iloc[0] / counts["count"].sum()

        with cells[i % columns].container(border=True):
            st.markdown(f"**{field}**")
            if requested:
                st.caption("Orange = requested value")
            else:
                st.markdown(share_badge(share) + f" :gray[{len(counts)} unique]")
            bar_chart(top_bars(counts), highlight=bool(requested))
            if len(counts) > MAX_BARS:
                st.caption(f"Showing the top {MAX_BARS} of {len(counts)} values.")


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

    st.write("#### Controlled")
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
        chart_grid(list(controlled), profiles, constraints)
    else:
        st.caption(
            "How often the LLM followed each request, counting rejected profiles. "
            "Charts show everything it generated."
        )
        table = analysis.compliance(profiles, rejected, constraints)
        st.dataframe(
            table.style.map(compliance_colour, subset=["compliance %"]),
            hide_index=True,
        )
        chart_grid(list(controlled), profiles + rejected, constraints)

    st.write("#### LLM-decided")
    st.caption(
        "Distributions across the saved profiles. A high share for the top value "
        "(red) means little diversity in that field."
    )
    free = {
        group: [f for f in fields if f not in controlled]
        for group, fields in analysis.FIELD_GROUPS.items()
    }
    free = {group: fields for group, fields in free.items() if fields}

    summary = analysis.diversity_summary(
        profiles, [f for fields in free.values() for f in fields]
    )
    st.dataframe(
        summary.style.map(share_colour, subset=["share of most common %"]),
        hide_index=True,
    )
    for group, fields in free.items():
        st.write(f"**{group}**")
        chart_grid(fields, profiles)

    with st.expander("Profiles table"):
        st.dataframe(analysis.read_csv(text))
