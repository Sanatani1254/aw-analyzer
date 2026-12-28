"""M5: Streamlit + Plotly dashboard for the ActivityWatch Desktop App Usage Analyzer.

Defaults strictly to Demo (synthetic) mode. Live ActivityWatch is queried only
when the user explicitly selects "Live ActivityWatch" in the sidebar.
Raw window titles are never displayed.
"""

from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aw_analyzer.models import DAILY_ANOMALY_FEATURES, run_models
from aw_analyzer.pipeline import filter_result_by_date, run_pipeline

DEMO_LABEL = "Demo (synthetic)"
LIVE_LABEL = "Live ActivityWatch"

CLUSTER_COLORS = {
    "Deep Focus": "#1f77b4",
    "Mixed / Shallow": "#ff7f0e",
    "Fragmented Switching": "#d62728",
    "Distraction / Break": "#9467bd",
    "Insufficient Data": "#7f7f7f",
}


def _pretty_category_label(min_col: str) -> str:
    return min_col.removeprefix("min_").replace("_", " ").title()


@st.cache_data(show_spinner=False)
def _load_demo_data(cache_buster: int) -> dict:
    """Generate synthetic demo data in memory (never touches ActivityWatch)."""
    _ = cache_buster
    return run_pipeline(source="demo")


def _load_live_data(start_date: date | None = None, end_date: date | None = None) -> dict:
    """Fetch live ActivityWatch data only when explicitly requested."""
    start_dt = datetime.combine(start_date, time.min).astimezone() if start_date else None
    end_dt = datetime.combine(end_date, time.max).astimezone() if end_date else None
    return run_pipeline(source="live", start=start_dt, end=end_dt)


def _render_overview_tab(data: dict) -> None:
    daily_df: pd.DataFrame = data["daily"]
    events_df: pd.DataFrame = data["events"]
    triggers_df: pd.DataFrame = data["triggers"]

    if daily_df.empty or events_df.empty:
        st.info("No active events in the selected date range.")
        return

    total_active_hr = daily_df["active_minutes"].sum() / 60.0
    total_active_min = daily_df["active_minutes"].sum()
    weighted_focus = (
        (daily_df["avg_focus_score"] * daily_df["active_minutes"]).sum() / total_active_min
        if total_active_min > 0
        else 0.0
    )
    deep_pct = (
        daily_df["deep_work_minutes"].sum() / total_active_min * 100.0
        if total_active_min > 0
        else 0.0
    )
    switches_per_hr = (
        daily_df["total_switches"].sum() / total_active_hr if total_active_hr > 0 else 0.0
    )
    unusual_days = int(daily_df["is_unusual"].sum()) if "is_unusual" in daily_df.columns else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Hours", f"{total_active_hr:.1f} h")
    c2.metric("Avg Focus Score", f"{weighted_focus:.1f} / 100")
    c3.metric("Deep Work", f"{deep_pct:.0f}%")
    c4.metric("Switches / hr", f"{switches_per_hr:.1f}")
    c5.metric("Unusual Days", f"{unusual_days}")

    st.subheader("Daily Time by Category")
    min_cols = sorted(c for c in daily_df.columns if c.startswith("min_"))
    if min_cols:
        chart_df = daily_df[["date"] + min_cols].copy()
        chart_df["date"] = chart_df["date"].astype(str)
        melted = chart_df.melt(id_vars="date", value_vars=min_cols, var_name="category", value_name="minutes")
        melted["category"] = melted["category"].map(_pretty_category_label)
        melted["hours"] = melted["minutes"] / 60.0
        fig = px.bar(
            melted,
            x="date",
            y="hours",
            color="category",
            labels={"date": "Workday (04:00 cutoff)", "hours": "Active Hours", "category": "Category"},
            barmode="stack",
        )
        fig.update_layout(height=360, legend_title_text="Category")
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)

    with left:
        st.subheader("Top Apps (no window titles)")
        app_totals = (
            events_df.groupby("app", as_index=False)["duration_sec"]
            .sum()
            .sort_values("duration_sec", ascending=False)
            .head(10)
        )
        app_totals["minutes"] = app_totals["duration_sec"] / 60.0
        app_totals["share_pct"] = app_totals["duration_sec"] / events_df["duration_sec"].sum() * 100.0
        fig_apps = px.bar(
            app_totals.sort_values("minutes", ascending=True),
            x="minutes",
            y="app",
            orientation="h",
            labels={"minutes": "Active Minutes", "app": "App"},
        )
        fig_apps.update_layout(height=320, yaxis_title="")
        st.plotly_chart(fig_apps, width="stretch")
        st.dataframe(
            app_totals[["app", "minutes", "share_pct"]].rename(
                columns={"app": "App", "minutes": "Minutes", "share_pct": "Share (%)"}
            ),
            hide_index=True,
            width="stretch",
        )

    with right:
        st.subheader("Distraction Triggers (10+ min blocks)")
        if triggers_df is None or triggers_df.empty:
            st.info("No distraction trigger data in this range.")
        else:
            min_uses = int(
                data.get("settings", {}).get("models", {}).get("min_trigger_app_uses", 5)
            )
            ranked = triggers_df[triggers_df["is_ranked"]].copy()
            unranked = triggers_df[~triggers_df["is_ranked"]].copy()
            if ranked.empty:
                st.info(f"No apps have at least {min_uses} uses yet for trigger-rate ranking.")
            else:
                ranked["trigger_rate_pct"] = ranked["trigger_rate"] * 100.0
                top_ranked = ranked.head(8)
                fig_trig = px.bar(
                    top_ranked.sort_values("trigger_rate_pct", ascending=True),
                    x="trigger_rate_pct",
                    y="app",
                    orientation="h",
                    hover_data=["app_uses", "trigger_count", "total_distraction_min"],
                    labels={"trigger_rate_pct": "Trigger Rate (%)", "app": "App"},
                )
                fig_trig.update_layout(height=320, yaxis_title="")
                st.plotly_chart(fig_trig, width="stretch")
                st.dataframe(
                    top_ranked[
                        ["rank", "app", "app_uses", "trigger_count", "trigger_rate_pct", "total_distraction_min"]
                    ].rename(
                        columns={
                            "rank": "Rank",
                            "app": "App",
                            "app_uses": "Uses",
                            "trigger_count": "Triggers",
                            "trigger_rate_pct": "Trigger Rate (%)",
                            "total_distraction_min": "Distraction Min",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
            if not unranked.empty:
                skipped = ", ".join(f"{r.app} ({r.app_uses} uses)" for r in unranked.itertuples(index=False))
                st.caption(f"Unranked (< {min_uses} uses): {skipped}")


def _render_sessions_tab(data: dict) -> None:
    sessions_df: pd.DataFrame = data["sessions"]
    profiles_df: pd.DataFrame = data["cluster_profiles"]

    if sessions_df.empty:
        st.info("No sessions available in the selected date range.")
        return

    st.subheader("Session Clusters (k = 3)")
    if profiles_df.empty:
        st.info("Fewer than 3 sessions in range — clustering skipped.")
    else:
        cols = st.columns(len(profiles_df))
        for col, row in zip(cols, profiles_df.itertuples(index=False)):
            with col:
                st.markdown(f"**{row.cluster_label}**")
                st.metric("Sessions", int(row.session_count))
                st.caption(
                    f"Avg duration: {row.avg_duration_min:.1f} min  \n"
                    f"Focus score: {row.focus_score:.1f}  \n"
                    f"Deep work: {row.deep_work_ratio * 100:.0f}% · "
                    f"Distraction: {row.distraction_ratio * 100:.0f}%  \n"
                    f"Switches/min: {row.switch_rate_per_min:.2f}"
                )

    st.subheader("Session Focus vs. Start Hour")
    plot_df = sessions_df.copy()
    plot_df["date_str"] = plot_df["date"].astype(str)
    fig = px.scatter(
        plot_df,
        x="hour_of_day",
        y="focus_score",
        size="duration_min",
        color="cluster_label",
        color_discrete_map=CLUSTER_COLORS,
        hover_data=["date_str", "dominant_category", "duration_min", "switch_rate_per_min", "deep_work_ratio"],
        labels={
            "hour_of_day": "Session Start Hour (local)",
            "focus_score": "Focus Score (0–100)",
            "cluster_label": "Cluster",
            "duration_min": "Duration (min)",
        },
    )
    fig.update_layout(height=420, xaxis=dict(range=[0, 24]))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Focus Score Distribution by Cluster")
    fig_box = px.box(
        plot_df,
        x="cluster_label",
        y="focus_score",
        color="cluster_label",
        color_discrete_map=CLUSTER_COLORS,
        points="all",
        labels={"cluster_label": "Cluster", "focus_score": "Focus Score (0–100)"},
    )
    fig_box.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig_box, width="stretch")


def _render_unusual_days_tab(data: dict) -> None:
    daily_df: pd.DataFrame = data["daily"]
    meta: dict = data["anomaly_meta"]

    if daily_df.empty:
        st.info("No daily data in the selected date range.")
        return

    if not meta.get("baseline_reliable", False):
        st.warning(
            f"Only {meta.get('day_count', 0)} workday(s) loaded. "
            f"At least {meta.get('min_days', 7)} days are needed for a reliable anomaly baseline."
        )

    st.subheader("Daily Activity & Unusual Day Flags")
    plot_df = daily_df.copy()
    plot_df["date_str"] = plot_df["date"].astype(str)
    plot_df["status"] = plot_df["is_unusual"].map({True: "Unusual", False: "Normal"})

    fig = px.bar(
        plot_df,
        x="date_str",
        y="active_minutes",
        color="status",
        color_discrete_map={"Normal": "#4c78a8", "Unusual": "#e45756"},
        hover_data=["anomaly_score", "switch_rate_per_hr", "deep_work_ratio", "distraction_ratio"],
        labels={"date_str": "Workday (04:00 cutoff)", "active_minutes": "Active Minutes", "status": "Status"},
    )
    fig.update_layout(height=360)
    st.plotly_chart(fig, width="stretch")

    flagged = plot_df[plot_df["is_unusual"]].sort_values("anomaly_score", ascending=False)
    st.subheader("Flagged Days & MAD Reasons")
    if flagged.empty:
        st.info("No unusual days flagged in this range.")
        return

    display_cols = [
        "date_str",
        "anomaly_score",
        "active_minutes",
        "switch_rate_per_hr",
        "deep_work_ratio",
        "distraction_ratio",
        "anomaly_reasons",
    ]
    st.dataframe(
        flagged[display_cols].rename(
            columns={
                "date_str": "Date",
                "anomaly_score": "Anomaly Score",
                "active_minutes": "Active Min",
                "switch_rate_per_hr": "Switches / hr",
                "deep_work_ratio": "Deep Ratio",
                "distraction_ratio": "Distraction Ratio",
                "anomaly_reasons": "Why Flagged (median / MAD)",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Compare Flagged Day Against Median")
    chosen_date = st.selectbox("Inspect flagged day", flagged["date_str"].tolist())
    chosen_row = flagged[flagged["date_str"] == chosen_date].iloc[0]
    comp_rows = []
    for feat in DAILY_ANOMALY_FEATURES:
        if feat in daily_df.columns:
            comp_rows.append(
                {
                    "Feature": feat,
                    "Flagged Day": round(float(chosen_row[feat]), 2),
                    "Median Day": round(float(daily_df[feat].median()), 2),
                }
            )
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="ActivityWatch Focus Analyzer", layout="wide")
    st.title("ActivityWatch Focus Analyzer")

    if "demo_refresh_count" not in st.session_state:
        st.session_state["demo_refresh_count"] = 0

    with st.sidebar:
        st.header("Data Source")
        source_choice = st.radio(
            "Choose input source",
            options=[DEMO_LABEL, LIVE_LABEL],
            index=0,
        )
        if st.button("Refresh data"):
            st.session_state["demo_refresh_count"] += 1
            st.session_state.pop("live_data", None)

        st.divider()
        st.caption(
            "🔒 **100% local privacy**: Window titles are never sent to any external "
            "service and are never displayed in this dashboard. Demo mode uses synthetic "
            "data only."
        )

    if source_choice == DEMO_LABEL:
        raw_result = _load_demo_data(st.session_state["demo_refresh_count"])
        st.caption("Showing **synthetic demo data**. Live ActivityWatch has not been queried.")
    else:
        st.info("Live mode reads from your local ActivityWatch server (KDE Plasma / awatcher).")
        if "live_data" not in st.session_state:
            try:
                with st.spinner("Reading local ActivityWatch server..."):
                    st.session_state["live_data"] = _load_live_data()
            except Exception as exc:
                st.error(f"Live ActivityWatch unavailable: {exc}")
                st.stop()
        raw_result = st.session_state["live_data"]

        ml_metrics = raw_result.get("ml_metrics", {})
        if ml_metrics.get("held_out_accuracy") is not None:
            st.sidebar.caption(
                f"Local title classifier held-out accuracy: "
                f"**{ml_metrics['held_out_accuracy'] * 100:.1f}%** "
                f"({ml_metrics['unique_count']} unique titles, "
                f"{ml_metrics['duplicates_removed']} dupes removed)"
            )

    daily_all: pd.DataFrame = raw_result["daily"]
    if daily_all.empty:
        st.warning("No active events found.")
        return

    min_date = daily_all["date"].min()
    max_date = daily_all["date"].max()
    with st.sidebar:
        selected_range = st.date_input(
            "Workday range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key=f"workday_range_{source_choice}",
        )

    if isinstance(selected_range, tuple) and len(selected_range) == 2:
        start_d, end_d = selected_range
    else:
        start_d, end_d = min_date, max_date

    if start_d == min_date and end_d == max_date:
        view_data = raw_result
    else:
        filtered = filter_result_by_date(raw_result, start_d, end_d)
        # Recompute triggers cleanly for the selected window while preserving existing models.
        recomputed = run_models(
            filtered["events"],
            filtered["sessions"],
            filtered["daily"],
            settings=raw_result.get("settings"),
        )
        view_data = {
            **filtered,
            "sessions": recomputed["sessions"],
            "cluster_profiles": recomputed["cluster_profiles"],
            "daily": recomputed["daily"],
            "anomaly_meta": recomputed["anomaly_meta"],
            "triggers": recomputed["triggers"],
        }

    tab_overview, tab_sessions, tab_unusual = st.tabs(
        ["Overview", "Focus & Sessions", "Unusual Days"]
    )
    with tab_overview:
        _render_overview_tab(view_data)
    with tab_sessions:
        _render_sessions_tab(view_data)
    with tab_unusual:
        _render_unusual_days_tab(view_data)


if __name__ == "__main__":
    main()
