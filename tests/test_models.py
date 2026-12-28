"""Unit tests for M4 (aw_analyzer.models) using synthetic data only."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys

import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aw_analyzer.categorize import categorize_events
from aw_analyzer.collect import generate_synthetic_data
from aw_analyzer.features import build_features
from aw_analyzer.models import (
    cluster_sessions,
    detect_anomalous_days,
    find_distraction_triggers,
    run_models,
)

UTC = timezone.utc


def test_cluster_sessions_fixed_k3_and_readable_labels():
    rows = []
    # 3 clearly separated clusters: Deep Focus, Mixed/Fragmented, Distraction/Break
    for i in range(6):
        rows.append(
            {
                "session_id": i,
                "duration_min": 60.0,
                "deep_work_ratio": 0.92,
                "distraction_ratio": 0.0,
                "switch_rate_per_min": 0.05,
                "category_entropy": 0.2,
                "focus_score": 92.0,
                "share_coding": 0.92,
                "share_media_entertainment": 0.0,
                "share_communication": 0.08,
            }
        )
    for i in range(6, 12):
        rows.append(
            {
                "session_id": i,
                "duration_min": 25.0,
                "deep_work_ratio": 0.25,
                "distraction_ratio": 0.15,
                "switch_rate_per_min": 1.1,
                "category_entropy": 1.4,
                "focus_score": 38.0,
                "share_coding": 0.25,
                "share_media_entertainment": 0.15,
                "share_communication": 0.60,
            }
        )
    for i in range(12, 18):
        rows.append(
            {
                "session_id": i,
                "duration_min": 40.0,
                "deep_work_ratio": 0.05,
                "distraction_ratio": 0.85,
                "switch_rate_per_min": 0.15,
                "category_entropy": 0.5,
                "focus_score": 25.0,
                "share_coding": 0.05,
                "share_media_entertainment": 0.85,
                "share_communication": 0.10,
            }
        )

    sessions_df = pd.DataFrame(rows)
    clustered, profiles = cluster_sessions(sessions_df, n_clusters=3, random_state=42)

    assert clustered["cluster_id"].nunique() == 3
    assert profiles["cluster_label"].nunique() == 3
    assert set(profiles["cluster_label"]) == {
        "Deep Focus",
        "Fragmented Switching",
        "Distraction / Break",
    }
    # Deep Focus cluster should hold all 6 high-focus sessions.
    deep_rows = clustered[clustered["cluster_label"] == "Deep Focus"]
    assert len(deep_rows) == 6
    assert (deep_rows["deep_work_ratio"] > 0.9).all()


def test_cluster_sessions_small_dataset_guard():
    tiny = pd.DataFrame(
        [
            {"session_id": 0, "duration_min": 10.0, "deep_work_ratio": 1.0, "distraction_ratio": 0.0, "switch_rate_per_min": 0.0, "category_entropy": 0.0, "focus_score": 80.0},
            {"session_id": 1, "duration_min": 20.0, "deep_work_ratio": 0.5, "distraction_ratio": 0.2, "switch_rate_per_min": 0.3, "category_entropy": 0.8, "focus_score": 55.0},
        ]
    )
    clustered, profiles = cluster_sessions(tiny, n_clusters=3)
    assert (clustered["cluster_id"] == -1).all()
    assert (clustered["cluster_label"] == "Insufficient Data").all()
    assert profiles.empty


def test_detect_anomalous_days_flags_extreme_day_with_mad_reasons():
    rows = []
    for i in range(13):
        rows.append(
            {
                "date": date(2026, 12, 1) + timedelta(days=i),
                "active_minutes": 200.0 + (i % 3) * 10.0,
                "deep_work_ratio": 0.65,
                "distraction_ratio": 0.10,
                "switch_rate_per_hr": 4.0 + (i % 2) * 0.5,
                "after_hours_ratio": 0.15,
                "first_active_hour": 9.5,
                "last_active_hour": 21.5,
                "category_entropy": 1.1,
            }
        )
    # Inject one clearly extreme day.
    extreme_date = date(2026, 12, 14)
    rows.append(
        {
            "date": extreme_date,
            "active_minutes": 520.0,
            "deep_work_ratio": 0.12,
            "distraction_ratio": 0.55,
            "switch_rate_per_hr": 38.0,
            "after_hours_ratio": 0.68,
            "first_active_hour": 13.0,
            "last_active_hour": 27.0,
            "category_entropy": 2.4,
        }
    )

    daily_df = pd.DataFrame(rows)
    flagged, meta = detect_anomalous_days(
        daily_df, contamination=0.10, min_days=7, mad_z_threshold=2.0, random_state=42
    )
    assert meta["baseline_reliable"] is True
    extreme_row = flagged[flagged["date"] == extreme_date].iloc[0]
    assert bool(extreme_row["is_unusual"]) is True
    assert "MAD-z" in extreme_row["anomaly_reasons"]
    assert "switch rate" in extreme_row["anomaly_reasons"] or "active time" in extreme_row["anomaly_reasons"]


def test_detect_anomalous_days_tiny_history_guard():
    tiny = pd.DataFrame(
        [{"date": date(2026, 12, 1) + timedelta(days=i), "active_minutes": 180.0} for i in range(4)]
    )
    flagged, meta = detect_anomalous_days(tiny, min_days=7)
    assert meta["baseline_reliable"] is False
    assert (~flagged["is_unusual"]).all()


def test_find_distraction_triggers_min_5_uses_and_rate_ranking():
    base = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    events = []
    t = base

    def add(session_id: int, app: str, fg: str, minutes: float):
        nonlocal t
        events.append(
            {
                "session_id": session_id,
                "timestamp": t,
                "duration_sec": minutes * 60.0,
                "app": app,
                "focus_group": fg,
            }
        )
        t += timedelta(minutes=minutes)

    # `rare_app`: 2 uses, BOTH trigger 12-min distraction -> rate 1.0, but UNRANKED (< 5 uses).
    for s in [0, 1]:
        add(s, "rare_app", "shallow", 3)
        add(s, "vlc", "distraction", 12)

    # `slack`: 5 uses, 3 trigger 10+ min distraction -> rate 0.60, RANK #1.
    for s in [2, 3, 4]:
        add(s, "slack", "shallow", 2)
        add(s, "firefox", "distraction", 11)
    # 4th use: distraction only 8 min (< 10 min) -> does NOT count as trigger.
    add(5, "slack", "shallow", 2)
    add(5, "firefox", "distraction", 8)
    # 5th use: followed by code -> does NOT count.
    add(6, "slack", "shallow", 2)
    add(6, "code", "deep", 20)

    # `code`: 7 uses total (1 in session 6 + 2 adjacent events collapsed to 1 in session 7
    # + 5 in sessions 8..12), 1 triggers a 15-min distraction -> rate 1/7 (~0.143), RANK #2.
    add(7, "code", "deep", 10)
    add(7, "code", "deep", 10)
    add(7, "vlc", "distraction", 15)
    for s in [8, 9, 10, 11, 12]:
        add(s, "code", "deep", 15)

    triggers = find_distraction_triggers(
        pd.DataFrame(events), distraction_block_min=10.0, min_app_uses=5
    )

    # Ranked apps come first ordered by trigger_rate desc.
    ranked = triggers[triggers["is_ranked"]]
    unranked = triggers[~triggers["is_ranked"]]

    assert ranked["app"].tolist() == ["slack", "code"]
    assert ranked["rank"].tolist() == [1, 2]
    assert ranked["app_uses"].tolist() == [5, 7]
    assert ranked["trigger_count"].tolist() == [3, 1]
    assert ranked["trigger_rate"].iloc[0] == pytest.approx(0.6)
    assert ranked["trigger_rate"].iloc[1] == pytest.approx(1.0 / 7.0)

    # `rare_app` is unranked despite 100% trigger_rate.
    assert unranked["app"].tolist() == ["rare_app"]
    assert unranked["trigger_rate"].iloc[0] == pytest.approx(1.0)
    assert pd.isna(unranked["rank"].iloc[0])


def test_run_models_end_to_end_on_synthetic_data():
    ev = categorize_events(generate_synthetic_data(days=14, seed=42, tz=UTC))
    sessionized, sessions_df, daily_df = build_features(ev)
    out = run_models(sessionized, sessions_df, daily_df)

    assert out["sessions"]["cluster_id"].nunique() == 3
    assert len(out["cluster_profiles"]) == 3
    assert out["anomaly_meta"]["baseline_reliable"] is True
    assert out["daily"]["is_unusual"].any()
    assert out["triggers"]["is_ranked"].any()
