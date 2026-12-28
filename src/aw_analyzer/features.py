"""M3: Sessionization and focus feature engineering using config/settings.yaml.

Privacy rule: never log or print raw window titles.
"""

from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from aw_analyzer.collect import assign_workday, load_settings

DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parents[2] / "config" / "settings.yaml"

SESSION_BASE_COLUMNS = [
    "session_id",
    "date",
    "start_time",
    "end_time",
    "duration_min",
    "hour_of_day",
    "dominant_category",
    "unique_apps",
    "app_switches",
    "switch_rate_per_min",
    "longest_streak_min",
    "deep_work_ratio",
    "distraction_ratio",
    "category_entropy",
    "focus_score",
]

DAILY_BASE_COLUMNS = [
    "date",
    "active_minutes",
    "session_count",
    "avg_session_min",
    "longest_session_min",
    "first_active_hour",
    "last_active_hour",
    "after_hours_minutes",
    "after_hours_ratio",
    "total_switches",
    "switch_rate_per_hr",
    "deep_work_minutes",
    "deep_work_ratio",
    "distraction_minutes",
    "distraction_ratio",
    "avg_focus_score",
    "category_entropy",
]


def _slugify_category(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return slug or "uncategorized"


def _shannon_entropy(durations: list[float] | np.ndarray) -> float:
    """Compute base-2 Shannon entropy over non-negative durations."""
    arr = np.asarray(durations, dtype=float)
    total = arr.sum()
    if total <= 0:
        return 0.0
    probs = arr[arr > 0] / total
    return float(-(probs * np.log2(probs)).sum())


def _is_after_hours_hour(hour: int, after_hours_start: int, after_hours_end: int) -> bool:
    """Return True if local clock hour falls inside the configured after-hours window.

    Matches settings.yaml: hour >= after_hours_start OR hour < after_hours_end
    (when the window wraps past midnight, e.g. 20:00 through 05:59).
    """
    if after_hours_start >= after_hours_end:
        return hour >= after_hours_start or hour < after_hours_end
    return after_hours_start <= hour < after_hours_end


def after_hours_seconds(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    after_hours_start: int = 20,
    after_hours_end: int = 6,
) -> float:
    """Compute exact seconds inside [start, end) that fall in after_hours local time."""
    if end <= start:
        return 0.0

    total = 0.0
    cursor = start
    while cursor < end:
        next_hour = cursor.floor("h") + pd.Timedelta(hours=1)
        slice_end = min(end, next_hour)
        if _is_after_hours_hour(cursor.hour, after_hours_start, after_hours_end):
            total += (slice_end - cursor).total_seconds()
        cursor = slice_end
    return total


def _workday_hour_float(ts: pd.Timestamp, day_boundary_hour: int) -> float:
    """Convert timestamp to monotonic hour relative to the 04:00 workday.

    Hours between 00:00 and day_boundary_hour-1 are shifted by +24 so 01:30
    sorts cleanly after 23:30 (25.5 > 23.5).
    """
    clock_hour = ts.hour + ts.minute / 60.0 + ts.second / 3600.0
    if ts.hour < day_boundary_hour:
        return clock_hour + 24.0
    return clock_hour


def compute_focus_score(
    *,
    deep_work_ratio: float,
    longest_streak_min: float,
    switch_rate_per_min: float,
    target_streak_min: float,
    max_switch_rate_per_min: float,
    weights: dict[str, float],
) -> float:
    """Compute session focus_score (0–100) using the exact formula in settings.yaml."""
    streak_score = min(longest_streak_min / target_streak_min, 1.0) if target_streak_min > 0 else 1.0
    low_switch_score = (
        max(0.0, 1.0 - switch_rate_per_min / max_switch_rate_per_min)
        if max_switch_rate_per_min > 0
        else 1.0
    )

    w_deep = float(weights.get("deep_work_ratio", 0.50))
    w_streak = float(weights.get("streak_score", 0.25))
    w_switch = float(weights.get("low_switch_score", 0.25))

    raw = 100.0 * (
        w_deep * float(deep_work_ratio)
        + w_streak * float(streak_score)
        + w_switch * float(low_switch_score)
    )
    return float(max(0.0, min(100.0, raw)))


def _prepare_events(events_df: pd.DataFrame, day_boundary_hour: int) -> pd.DataFrame:
    """Sort events chronologically and ensure end_timestamp, date, category, focus_group exist."""
    df = events_df.copy()
    if df.empty:
        return df

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce").fillna(0.0)
    df = df[df["duration_sec"] > 0].copy()
    if df.empty:
        return df

    if "end_timestamp" not in df.columns:
        df["end_timestamp"] = df["timestamp"] + pd.to_timedelta(df["duration_sec"], unit="s")
    else:
        df["end_timestamp"] = pd.to_datetime(df["end_timestamp"])

    df["app"] = df["app"].fillna("Unknown").astype(str)
    if "category" not in df.columns:
        df["category"] = "Uncategorized"
    else:
        df["category"] = df["category"].fillna("Uncategorized").astype(str)

    if "focus_group" not in df.columns:
        df["focus_group"] = "neutral"
    else:
        df["focus_group"] = df["focus_group"].fillna("neutral").astype(str).str.lower()

    df = df.sort_values(["timestamp", "end_timestamp"]).reset_index(drop=True)
    # Always compute workday using the configured day_boundary_hour (04:00 local time).
    df["date"] = [assign_workday(ts, day_boundary_hour=day_boundary_hour) for ts in df["timestamp"]]
    return df


def assign_sessions(
    events_df: pd.DataFrame,
    *,
    gap_seconds: float = 300.0,
    day_boundary_hour: int = 4,
) -> pd.DataFrame:
    """Tag each event with a sequential session_id, splitting on gaps >= gap_seconds."""
    df = _prepare_events(events_df, day_boundary_hour=day_boundary_hour)
    if df.empty:
        out = df.copy()
        out["session_id"] = pd.Series(dtype="int64")
        return out

    session_ids: list[int] = [0]
    current_session = 0
    prev_end = df["end_timestamp"].iloc[0]

    for i in range(1, len(df)):
        curr_start = df["timestamp"].iloc[i]
        curr_end = df["end_timestamp"].iloc[i]
        gap = (curr_start - prev_end).total_seconds()
        if gap >= gap_seconds:
            current_session += 1
        session_ids.append(current_session)
        if curr_end > prev_end:
            prev_end = curr_end

    df["session_id"] = session_ids
    return df


def _longest_category_streak_sec(categories: list[str], durations_sec: list[float]) -> float:
    """Sum durations of consecutive same-category events and return the longest streak."""
    if not categories:
        return 0.0
    best = 0.0
    curr_cat = categories[0]
    curr_sum = float(durations_sec[0])
    for cat, dur in zip(categories[1:], durations_sec[1:]):
        if cat == curr_cat:
            curr_sum += float(dur)
        else:
            if curr_sum > best:
                best = curr_sum
            curr_cat = cat
            curr_sum = float(dur)
    return max(best, curr_sum)


def _count_app_switches(apps: list[str]) -> int:
    """Count transitions where consecutive events use a different app."""
    if len(apps) < 2:
        return 0
    return sum(1 for prev, curr in zip(apps[:-1], apps[1:]) if curr != prev)


def compute_session_features(
    sessionized_events_df: pd.DataFrame,
    *,
    settings: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Aggregate per-session focus, switching, entropy, and category share features."""
    cfg = settings or load_settings(DEFAULT_SETTINGS_PATH)
    time_cfg = cfg.get("time", {})
    feat_cfg = cfg.get("features", {})

    day_boundary_hour = int(time_cfg.get("day_boundary_hour", 4))
    weights = feat_cfg.get("focus_score_weights", {})
    target_streak_min = float(feat_cfg.get("target_streak_min", 25.0))
    max_switch_rate_per_min = float(feat_cfg.get("max_switch_rate_per_min", 2.0))

    if sessionized_events_df is None or sessionized_events_df.empty:
        return pd.DataFrame(columns=SESSION_BASE_COLUMNS)

    df = sessionized_events_df.sort_values(["session_id", "timestamp"]).reset_index(drop=True)
    all_categories = sorted(df["category"].astype(str).unique().tolist())

    rows: list[dict[str, Any]] = []
    for session_id, group in df.groupby("session_id", sort=True):
        durations_sec = group["duration_sec"].astype(float).tolist()
        total_sec = sum(durations_sec)
        duration_min = total_sec / 60.0

        apps = group["app"].astype(str).tolist()
        cats = group["category"].astype(str).tolist()
        focus_groups = group["focus_group"].astype(str).str.lower().tolist()

        cat_totals = group.groupby("category")["duration_sec"].sum()
        dominant_category = str(cat_totals.idxmax())
        entropy = _shannon_entropy(cat_totals.values)

        deep_sec = sum(d for d, fg in zip(durations_sec, focus_groups) if fg == "deep")
        dist_sec = sum(d for d, fg in zip(durations_sec, focus_groups) if fg == "distraction")
        deep_ratio = deep_sec / total_sec if total_sec > 0 else 0.0
        dist_ratio = dist_sec / total_sec if total_sec > 0 else 0.0

        app_switches = _count_app_switches(apps)
        switch_rate_per_min = app_switches / duration_min if duration_min > 0 else 0.0
        longest_streak_min = _longest_category_streak_sec(cats, durations_sec) / 60.0

        focus_score = compute_focus_score(
            deep_work_ratio=deep_ratio,
            longest_streak_min=longest_streak_min,
            switch_rate_per_min=switch_rate_per_min,
            target_streak_min=target_streak_min,
            max_switch_rate_per_min=max_switch_rate_per_min,
            weights=weights,
        )

        start_time = group["timestamp"].min()
        end_time = group["end_timestamp"].max()
        hour_of_day = start_time.hour + start_time.minute / 60.0

        row: dict[str, Any] = {
            "session_id": int(session_id),
            "date": assign_workday(start_time, day_boundary_hour=day_boundary_hour),
            "start_time": start_time,
            "end_time": end_time,
            "duration_min": float(duration_min),
            "hour_of_day": float(hour_of_day),
            "dominant_category": dominant_category,
            "unique_apps": int(len(set(apps))),
            "app_switches": int(app_switches),
            "switch_rate_per_min": float(switch_rate_per_min),
            "longest_streak_min": float(longest_streak_min),
            "deep_work_ratio": float(deep_ratio),
            "distraction_ratio": float(dist_ratio),
            "category_entropy": float(entropy),
            "focus_score": float(focus_score),
        }

        for cat in all_categories:
            col = f"share_{_slugify_category(cat)}"
            row[col] = float(cat_totals.get(cat, 0.0) / total_sec) if total_sec > 0 else 0.0

        rows.append(row)

    return pd.DataFrame(rows)


def compute_daily_features(
    sessionized_events_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    *,
    settings: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Aggregate daily behavioral features using the 04:00 local workday boundary."""
    cfg = settings or load_settings(DEFAULT_SETTINGS_PATH)
    time_cfg = cfg.get("time", {})

    day_boundary_hour = int(time_cfg.get("day_boundary_hour", 4))
    after_hours_start = int(time_cfg.get("after_hours_start", 20))
    after_hours_end = int(time_cfg.get("after_hours_end", 6))

    if sessionized_events_df is None or sessionized_events_df.empty:
        return pd.DataFrame(columns=DAILY_BASE_COLUMNS)

    df = sessionized_events_df.copy()
    all_categories = sorted(df["category"].astype(str).unique().tolist())

    rows: list[dict[str, Any]] = []
    for day, group in df.groupby("date", sort=True):
        group = group.sort_values("timestamp")
        total_sec = float(group["duration_sec"].sum())
        active_min = total_sec / 60.0

        cat_totals = group.groupby("category")["duration_sec"].sum()
        entropy = _shannon_entropy(cat_totals.values)

        deep_sec = float(group.loc[group["focus_group"] == "deep", "duration_sec"].sum())
        dist_sec = float(group.loc[group["focus_group"] == "distraction", "duration_sec"].sum())

        ah_sec = sum(
            after_hours_seconds(
                row.timestamp,
                row.end_timestamp,
                after_hours_start=after_hours_start,
                after_hours_end=after_hours_end,
            )
            for row in group.itertuples(index=False)
        )
        ah_min = ah_sec / 60.0

        day_sessions = (
            sessions_df[sessions_df["date"] == day]
            if sessions_df is not None and not sessions_df.empty
            else pd.DataFrame()
        )
        if not day_sessions.empty:
            session_count = int(len(day_sessions))
            avg_session_min = float(day_sessions["duration_min"].mean())
            longest_session_min = float(day_sessions["duration_min"].max())
            total_switches = int(day_sessions["app_switches"].sum())
            sess_dur_sum = float(day_sessions["duration_min"].sum())
            avg_focus_score = (
                float(
                    (day_sessions["focus_score"] * day_sessions["duration_min"]).sum()
                    / sess_dur_sum
                )
                if sess_dur_sum > 0
                else 0.0
            )
        else:
            session_count = 0
            avg_session_min = 0.0
            longest_session_min = 0.0
            total_switches = 0
            avg_focus_score = 0.0

        switch_rate_per_hr = total_switches / (active_min / 60.0) if active_min > 0 else 0.0
        first_active_hour = float(
            min(_workday_hour_float(ts, day_boundary_hour) for ts in group["timestamp"])
        )
        last_active_hour = float(
            max(_workday_hour_float(ts, day_boundary_hour) for ts in group["end_timestamp"])
        )

        row: dict[str, Any] = {
            "date": day,
            "active_minutes": float(active_min),
            "session_count": session_count,
            "avg_session_min": avg_session_min,
            "longest_session_min": longest_session_min,
            "first_active_hour": first_active_hour,
            "last_active_hour": last_active_hour,
            "after_hours_minutes": float(ah_min),
            "after_hours_ratio": float(ah_min / active_min) if active_min > 0 else 0.0,
            "total_switches": total_switches,
            "switch_rate_per_hr": float(switch_rate_per_hr),
            "deep_work_minutes": float(deep_sec / 60.0),
            "deep_work_ratio": float(deep_sec / total_sec) if total_sec > 0 else 0.0,
            "distraction_minutes": float(dist_sec / 60.0),
            "distraction_ratio": float(dist_sec / total_sec) if total_sec > 0 else 0.0,
            "avg_focus_score": avg_focus_score,
            "category_entropy": float(entropy),
        }

        for cat in all_categories:
            col = f"min_{_slugify_category(cat)}"
            row[col] = float(cat_totals.get(cat, 0.0) / 60.0)

        rows.append(row)

    return pd.DataFrame(rows)


def build_features(
    categorized_events_df: pd.DataFrame,
    *,
    settings: dict[str, Any] | None = None,
    settings_path: Path | str = DEFAULT_SETTINGS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run sessionization, session features, and daily features end-to-end.

    Returns `(sessionized_events_df, sessions_df, daily_df)`.
    """
    cfg = settings if settings is not None else load_settings(settings_path)
    gap_seconds = float(cfg.get("sessions", {}).get("gap_seconds", 300.0))
    day_boundary_hour = int(cfg.get("time", {}).get("day_boundary_hour", 4))

    sessionized = assign_sessions(
        categorized_events_df,
        gap_seconds=gap_seconds,
        day_boundary_hour=day_boundary_hour,
    )
    sessions_df = compute_session_features(sessionized, settings=cfg)
    daily_df = compute_daily_features(sessionized, sessions_df, settings=cfg)
    return sessionized, sessions_df, daily_df
