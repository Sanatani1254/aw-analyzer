"""Unit tests for M3 (aw_analyzer.features) using synthetic data only."""

from datetime import date, datetime, timezone
import math
from pathlib import Path
import sys

import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aw_analyzer.categorize import categorize_events
from aw_analyzer.collect import generate_synthetic_data, load_settings
from aw_analyzer.features import (
    after_hours_seconds,
    assign_sessions,
    build_features,
    compute_focus_score,
)

UTC = timezone.utc


def _ts(hour: int, minute: int = 0, second: int = 0, day: int = 10) -> datetime:
    return datetime(2026, 12, day, hour, minute, second, tzinfo=UTC)


def test_five_minute_gap_splits_sessions():
    events = pd.DataFrame(
        [
            {"timestamp": _ts(9, 0), "duration_sec": 600, "app": "code", "category": "Coding", "focus_group": "deep"},
            # Gap of 299s (< 5 min): stays in session 0.
            {"timestamp": _ts(9, 14, 59), "duration_sec": 300, "app": "konsole", "category": "Coding", "focus_group": "deep"},
            # Gap of exactly 300s (5 min): starts session 1.
            {"timestamp": _ts(9, 24, 59), "duration_sec": 300, "app": "slack", "category": "Communication", "focus_group": "shallow"},
            # Gap of 600s (10 min): starts session 2.
            {"timestamp": _ts(9, 39, 59), "duration_sec": 600, "app": "obsidian", "category": "Docs & Writing", "focus_group": "deep"},
        ]
    )

    sessionized = assign_sessions(events, gap_seconds=300, day_boundary_hour=4)
    assert sessionized["session_id"].tolist() == [0, 0, 1, 2]


def test_04_am_boundary_and_after_hours_definition():
    events = pd.DataFrame(
        [
            # 19:45–20:15 (30 min): 15 min normal + 15 min after-hours, workday Dec 10.
            {"timestamp": _ts(19, 45, day=10), "duration_sec": 1800, "app": "code", "category": "Coding", "focus_group": "deep"},
            # 02:30–03:30 (60 min): all after-hours, still workday Dec 10 (< 04:00).
            {"timestamp": _ts(2, 30, day=11), "duration_sec": 3600, "app": "code", "category": "Coding", "focus_group": "deep"},
            # 04:00–05:00 (60 min): all after-hours (< 06:00), workday Dec 11.
            {"timestamp": _ts(4, 0, day=11), "duration_sec": 3600, "app": "obsidian", "category": "Docs & Writing", "focus_group": "deep"},
        ]
    )

    # Check direct slicer helper across 20:00 boundary.
    assert after_hours_seconds(
        pd.Timestamp(_ts(19, 45, day=10)),
        pd.Timestamp(_ts(20, 15, day=10)),
        after_hours_start=20,
        after_hours_end=6,
    ) == pytest.approx(900.0)

    _, sessions_df, daily_df = build_features(events)
    assert daily_df["date"].tolist() == [date(2026, 12, 10), date(2026, 12, 11)]

    dec10 = daily_df[daily_df["date"] == date(2026, 12, 10)].iloc[0]
    assert dec10["active_minutes"] == pytest.approx(90.0)
    assert dec10["after_hours_minutes"] == pytest.approx(75.0)
    assert dec10["after_hours_ratio"] == pytest.approx(75.0 / 90.0)
    # 03:30 should appear as 27.5 (> 20.25), monotonic across midnight.
    assert dec10["last_active_hour"] == pytest.approx(27.5)

    dec11 = daily_df[daily_df["date"] == date(2026, 12, 11)].iloc[0]
    assert dec11["active_minutes"] == pytest.approx(60.0)
    assert dec11["after_hours_ratio"] == pytest.approx(1.0)
    assert len(sessions_df) == 3


def test_duration_conservation_and_focus_score_formula():
    cfg = load_settings()
    weights = cfg["features"]["focus_score_weights"]

    # Check exact formula match on a known hand-computed case.
    # deep=0.8, streak=12.5/25=0.5, switch_rate=0.5 -> low_switch=1 - 0.5/2.0 = 0.75
    # focus_score = 100 * (0.50*0.8 + 0.25*0.5 + 0.25*0.75) = 71.25
    score = compute_focus_score(
        deep_work_ratio=0.8,
        longest_streak_min=12.5,
        switch_rate_per_min=0.5,
        target_streak_min=25.0,
        max_switch_rate_per_min=2.0,
        weights=weights,
    )
    assert score == pytest.approx(71.25)

    # Full 14-day synthetic pipeline check.
    events = categorize_events(generate_synthetic_data(days=14, seed=42, tz=UTC))
    sessionized, sessions_df, daily_df = build_features(events, settings=cfg)

    expected_total_min = events["duration_sec"].sum() / 60.0
    assert sessionized["duration_sec"].sum() / 60.0 == pytest.approx(expected_total_min)
    assert sessions_df["duration_min"].sum() == pytest.approx(expected_total_min)
    assert daily_df["active_minutes"].sum() == pytest.approx(expected_total_min)

    # Category minute columns on daily_df should also conserve total active duration.
    min_cols = [c for c in daily_df.columns if c.startswith("min_")]
    assert daily_df[min_cols].to_numpy().sum() == pytest.approx(expected_total_min)

    # Focus scores stay bounded in [0, 100], entropy >= 0.
    assert ((sessions_df["focus_score"] >= 0.0) & (sessions_df["focus_score"] <= 100.0)).all()
    assert (sessions_df["category_entropy"] >= 0.0).all()
    assert math.isfinite(daily_df["avg_focus_score"].mean())
    assert daily_df["date"].nunique() == 14


def test_entropy_and_empty_inputs():
    empty = pd.DataFrame(columns=["timestamp", "end_timestamp", "duration_sec", "app", "title", "date", "category", "focus_group"])
    sess_ev, sess_df, daily_df = build_features(empty)
    assert sess_ev.empty and sess_df.empty and daily_df.empty

    # Single category session has zero entropy and 100 focus score for long deep streak.
    single = pd.DataFrame(
        [
            {"timestamp": _ts(9, 0), "duration_sec": 1800, "app": "code", "category": "Coding", "focus_group": "deep"},
        ]
    )
    _, s_df, d_df = build_features(single)
    assert s_df["category_entropy"].iloc[0] == pytest.approx(0.0)
    assert s_df["focus_score"].iloc[0] == pytest.approx(100.0)
    assert d_df["avg_focus_score"].iloc[0] == pytest.approx(100.0)
