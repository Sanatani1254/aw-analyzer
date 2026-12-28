"""Unit tests for M1 (aw_analyzer.collect) using synthetic data only."""

from datetime import date, datetime, timezone
from pathlib import Path
import sys

import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aw_analyzer.collect import (
    AFK_COLUMNS,
    EVENT_COLUMNS,
    WINDOW_COLUMNS,
    assign_workday,
    discover_buckets,
    generate_synthetic_data,
    generate_synthetic_raw_events,
    remove_afk_time,
)

UTC = timezone.utc


def _ts(hour: int, minute: int = 0, day: int = 10) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


def test_assign_workday_uses_04_am_boundary():
    assert assign_workday(_ts(3, 59, day=11), day_boundary_hour=4) == date(2026, 12, 10)
    assert assign_workday(_ts(4, 0, day=11), day_boundary_hour=4) == date(2026, 12, 11)
    assert assign_workday(_ts(23, 30, day=10), day_boundary_hour=4) == date(2026, 12, 10)


def test_remove_afk_clips_splits_and_drops():
    window_df = pd.DataFrame(
        [
            # Event 1: 09:00-09:30 (1800s), straddles an AFK gap from 09:10-09:20 -> split into 2 x 600s
            {"timestamp": _ts(9, 0), "duration_sec": 1800, "app": "code", "title": "main.py"},
            # Event 2: 09:12-09:18 (360s), completely inside AFK -> dropped
            {"timestamp": _ts(9, 12), "duration_sec": 360, "app": "firefox", "title": "Idle Tab"},
            # Event 3: 10:00-10:20 (1200s), only 10:05-10:15 is not-afk -> clipped to 600s
            {"timestamp": _ts(10, 0), "duration_sec": 1200, "app": "obsidian", "title": "notes.md"},
        ],
        columns=WINDOW_COLUMNS,
    )
    afk_df = pd.DataFrame(
        [
            {"timestamp": _ts(9, 0), "duration_sec": 600, "status": "not-afk"},
            {"timestamp": _ts(9, 10), "duration_sec": 600, "status": "afk"},
            {"timestamp": _ts(9, 20), "duration_sec": 600, "status": "not-afk"},
            {"timestamp": _ts(10, 5), "duration_sec": 600, "status": "not-afk"},
        ],
        columns=AFK_COLUMNS,
    )

    cleaned = remove_afk_time(window_df, afk_df, target_tz=UTC)
    assert list(cleaned.columns) == EVENT_COLUMNS
    assert len(cleaned) == 3
    assert cleaned["duration_sec"].tolist() == [600.0, 600.0, 600.0]
    assert cleaned["app"].tolist() == ["code", "code", "obsidian"]
    assert cleaned["timestamp"].iloc[1] == pd.Timestamp(_ts(9, 20))
    assert cleaned["timestamp"].iloc[2] == pd.Timestamp(_ts(10, 5))


def test_remove_afk_merges_overlapping_not_afk_intervals():
    window_df = pd.DataFrame(
        [{"timestamp": _ts(9, 0), "duration_sec": 600, "app": "code", "title": "a.py"}],
        columns=WINDOW_COLUMNS,
    )
    afk_df = pd.DataFrame(
        [
            {"timestamp": _ts(9, 0), "duration_sec": 400, "status": "not-afk"},
            {"timestamp": _ts(9, 5), "duration_sec": 300, "status": "not-afk"},
        ],
        columns=AFK_COLUMNS,
    )

    cleaned = remove_afk_time(window_df, afk_df, target_tz=UTC)
    assert len(cleaned) == 1
    assert cleaned["duration_sec"].iloc[0] == 600.0


def test_remove_afk_empty_inputs():
    empty_win = pd.DataFrame(columns=WINDOW_COLUMNS)
    empty_afk = pd.DataFrame(columns=AFK_COLUMNS)
    res = remove_afk_time(empty_win, empty_afk, target_tz=UTC)
    assert res.empty
    assert list(res.columns) == EVENT_COLUMNS


def test_discover_buckets_handles_awatcher_metadata():
    buckets = {
        "aw-watcher-window_old-laptop": {
            "type": "currentwindow",
            "client": "aw-watcher-window",
            "hostname": "old-laptop",
            "last_updated": "2026-10-01T10:00:00+00:00",
        },
        "awatcher-window_kde-box": {
            "type": "currentwindow",
            "client": "awatcher",
            "hostname": "kde-box",
            "last_updated": "2026-12-28T09:00:00+00:00",
        },
        "awatcher-afk_kde-box": {
            "type": "afkstatus",
            "client": "awatcher",
            "hostname": "kde-box",
            "last_updated": "2026-12-28T09:00:00+00:00",
        },
    }

    win_id, afk_id = discover_buckets(buckets, preferred_hostname="kde-box")
    assert win_id == "awatcher-window_kde-box"
    assert afk_id == "awatcher-afk_kde-box"


def test_discover_buckets_raises_when_missing_afk():
    buckets = {
        "only-window": {"type": "currentwindow", "hostname": "kde-box"},
    }
    with pytest.raises(ValueError, match="No AFK bucket"):
        discover_buckets(buckets)


def test_fetch_live_events_blocks_non_local_host():
    from aw_analyzer.collect import fetch_live_events

    bad_settings = {"activitywatch": {"host": "evil.example", "port": 5600}}
    with pytest.raises(ValueError, match="non-local ActivityWatch host"):
        fetch_live_events(settings=bad_settings)


def test_synthetic_generator_is_reproducible_and_realistic():
    raw_win, raw_afk = generate_synthetic_raw_events(days=14, seed=42, tz=UTC)
    ev1 = generate_synthetic_data(days=14, seed=42, tz=UTC)
    ev2 = generate_synthetic_data(days=14, seed=42, tz=UTC)

    assert not raw_win.empty and not raw_afk.empty
    assert ev1.equals(ev2)
    assert list(ev1.columns) == EVENT_COLUMNS
    assert (ev1["duration_sec"] > 0).all()
    # AFK subtraction should reduce total window duration when mid-session AFK breaks exist.
    assert ev1["duration_sec"].sum() < raw_win["duration_sec"].sum()
    # Should span 14 workdays and include late-night events (00:00–03:59) rolled into prior workday.
    assert ev1["date"].nunique() == 14
    late_hours = ev1["timestamp"].dt.hour < 4
    assert late_hours.any()
    for row in ev1[late_hours].itertuples(index=False):
        assert row.date == (row.timestamp - pd.Timedelta(hours=4)).date()
