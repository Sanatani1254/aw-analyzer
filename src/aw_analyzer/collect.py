"""M1: Collect ActivityWatch events, remove AFK/idle time, and generate synthetic data.

Privacy rule: never log or print raw window titles.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
import random
import socket
from typing import Any

import pandas as pd
import yaml

from aw_analyzer.paths import ensure_user_files, get_bundled_config_dir

WINDOW_COLUMNS = ["timestamp", "duration_sec", "app", "title"]
AFK_COLUMNS = ["timestamp", "duration_sec", "status"]
EVENT_COLUMNS = ["timestamp", "end_timestamp", "duration_sec", "app", "title", "date"]

DEFAULT_SETTINGS_PATH = get_bundled_config_dir() / "settings.yaml"


def load_settings(path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML project settings from the user app data folder or an explicit path."""
    target = Path(path) if path is not None else ensure_user_files()["settings"]
    with open(target, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def get_local_tz() -> tzinfo:
    """Return the system's current local timezone."""
    return datetime.now().astimezone().tzinfo or timezone.utc


def assign_workday(ts: pd.Timestamp | datetime, day_boundary_hour: int = 4) -> date:
    """Map a local timestamp to its workday using day_boundary_hour (default 04:00).

    Events between 00:00 and 03:59 local time belong to the previous workday.
    """
    return (ts - timedelta(hours=day_boundary_hour)).date()


def _normalize_timestamp_series(series: pd.Series, target_tz: tzinfo) -> pd.Series:
    """Parse timestamps as tz-aware datetimes converted to target_tz."""
    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    return parsed.dt.tz_convert(target_tz)


def _merge_intervals(
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Sort and merge overlapping or touching [start, end) intervals."""
    if not intervals:
        return []

    sorted_intervals = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[pd.Timestamp, pd.Timestamp]] = [sorted_intervals[0]]

    for start, end in sorted_intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    return merged


def remove_afk_time(
    window_events_df: pd.DataFrame,
    afk_events_df: pd.DataFrame,
    *,
    day_boundary_hour: int = 4,
    min_event_duration_sec: float = 1.0,
    target_tz: tzinfo | None = None,
) -> pd.DataFrame:
    """Intersect window events with `not-afk` intervals so idle time is removed.

    Events fully inside AFK are dropped. Events that overlap AFK boundaries are
    clipped, and events spanning an AFK gap are split into separate active rows.
    """
    if window_events_df is None or window_events_df.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    if afk_events_df is None or afk_events_df.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    tz = target_tz or get_local_tz()

    # 1. Build disjoint, sorted `not-afk` intervals.
    afk = afk_events_df.copy()
    afk["timestamp"] = _normalize_timestamp_series(afk["timestamp"], tz)
    afk["duration_sec"] = pd.to_numeric(afk["duration_sec"], errors="coerce").fillna(0.0)
    afk["status"] = afk["status"].astype(str).str.strip().str.lower()

    active_raw: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for row in afk.itertuples(index=False):
        if pd.isna(row.timestamp) or row.duration_sec <= 0:
            continue
        if row.status == "not-afk":
            start = row.timestamp
            end = start + pd.to_timedelta(row.duration_sec, unit="s")
            active_raw.append((start, end))

    active_intervals = _merge_intervals(active_raw)
    if not active_intervals:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    # 2. Clean and sort window events.
    win = window_events_df.copy()
    win["timestamp"] = _normalize_timestamp_series(win["timestamp"], tz)
    win["duration_sec"] = pd.to_numeric(win["duration_sec"], errors="coerce").fillna(0.0)
    win["app"] = win["app"].fillna("Unknown").astype(str)
    win["title"] = win["title"].fillna("").astype(str)
    win = win.dropna(subset=["timestamp"])
    win = win[win["duration_sec"] > 0].sort_values("timestamp").reset_index(drop=True)

    # 3. Sweep-line intersection against merged `not-afk` intervals.
    rows: list[dict[str, Any]] = []
    afk_idx = 0
    num_afk = len(active_intervals)

    for row in win.itertuples(index=False):
        w_start = row.timestamp
        w_end = w_start + pd.to_timedelta(row.duration_sec, unit="s")

        # Advance past `not-afk` intervals that ended before this window event started.
        while afk_idx < num_afk and active_intervals[afk_idx][1] <= w_start:
            afk_idx += 1

        j = afk_idx
        while j < num_afk and active_intervals[j][0] < w_end:
            a_start, a_end = active_intervals[j]
            overlap_start = max(w_start, a_start)
            overlap_end = min(w_end, a_end)
            duration = (overlap_end - overlap_start).total_seconds()

            if duration >= min_event_duration_sec and duration > 0:
                rows.append(
                    {
                        "timestamp": overlap_start,
                        "end_timestamp": overlap_end,
                        "duration_sec": float(duration),
                        "app": row.app,
                        "title": row.title,
                        "date": assign_workday(overlap_start, day_boundary_hour),
                    }
                )
            j += 1

    if not rows:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    result = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    # Keep timestamp and end_timestamp at matching precision under pandas 3.x.
    result["end_timestamp"] = result["end_timestamp"].astype(result["timestamp"].dtype)
    return result.sort_values("timestamp").reset_index(drop=True)


def _bucket_sort_key(
    bucket_id: str,
    meta: dict[str, Any],
    preferred_host: str | None,
) -> tuple[int, int, str]:
    """Rank candidate buckets: hostname match, awatcher preference, recency."""
    hostname = str(meta.get("hostname", "")).lower()
    client = str(meta.get("client", "")).lower()
    bid_lower = bucket_id.lower()

    host_match = 1 if (preferred_host and hostname == preferred_host.lower()) else 0
    is_awatcher = 1 if ("awatcher" in client or "awatcher" in bid_lower) else 0
    last_updated = str(meta.get("last_updated") or meta.get("created") or "")
    return (host_match, is_awatcher, last_updated)


def discover_buckets(
    buckets: dict[str, dict[str, Any]],
    *,
    preferred_hostname: str | None = None,
) -> tuple[str, str]:
    """Find matching window and AFK bucket IDs, compatible with KDE Plasma awatcher.

    Matches by ActivityWatch event `type` (`currentwindow` and `afkstatus`) first,
    then falls back to bucket ID/client substring checks.
    """
    if not buckets:
        raise ValueError("No ActivityWatch buckets found.")

    host = preferred_hostname if preferred_hostname is not None else socket.gethostname()

    window_candidates: list[tuple[str, dict[str, Any]]] = []
    afk_candidates: list[tuple[str, dict[str, Any]]] = []

    for bucket_id, meta in buckets.items():
        btype = str(meta.get("type", "")).strip().lower()
        if btype == "currentwindow":
            window_candidates.append((bucket_id, meta))
        elif btype == "afkstatus":
            afk_candidates.append((bucket_id, meta))

    # Fallback when bucket metadata omits `type` (e.g., unusual custom wrappers).
    if not window_candidates:
        for bucket_id, meta in buckets.items():
            label = f"{bucket_id} {meta.get('client', '')}".lower()
            if "window" in label and "afk" not in label:
                window_candidates.append((bucket_id, meta))
    if not afk_candidates:
        for bucket_id, meta in buckets.items():
            label = f"{bucket_id} {meta.get('client', '')}".lower()
            if "afk" in label:
                afk_candidates.append((bucket_id, meta))

    available = ", ".join(
        f"{bid} (type={meta.get('type', 'unknown')})" for bid, meta in sorted(buckets.items())
    )
    if not window_candidates:
        raise ValueError(f"No window bucket found. Available buckets: {available}")
    if not afk_candidates:
        raise ValueError(f"No AFK bucket found. Available buckets: {available}")

    window_bucket = max(
        window_candidates, key=lambda item: _bucket_sort_key(item[0], item[1], host)
    )[0]
    afk_bucket = max(
        afk_candidates, key=lambda item: _bucket_sort_key(item[0], item[1], host)
    )[0]
    return window_bucket, afk_bucket


def _events_to_window_df(events: list[Any]) -> pd.DataFrame:
    """Convert aw-core Event objects into a raw window DataFrame."""
    rows = []
    for ev in events:
        data = ev.data or {}
        rows.append(
            {
                "timestamp": ev.timestamp,
                "duration_sec": ev.duration.total_seconds(),
                "app": str(data.get("app", "Unknown")),
                "title": str(data.get("title", "")),
            }
        )
    return pd.DataFrame(rows, columns=WINDOW_COLUMNS)


def _events_to_afk_df(events: list[Any]) -> pd.DataFrame:
    """Convert aw-core Event objects into a raw AFK DataFrame."""
    rows = []
    for ev in events:
        data = ev.data or {}
        rows.append(
            {
                "timestamp": ev.timestamp,
                "duration_sec": ev.duration.total_seconds(),
                "status": str(data.get("status", "afk")),
            }
        )
    return pd.DataFrame(rows, columns=AFK_COLUMNS)


def fetch_live_events(
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    settings: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Fetch active-only window events from a local ActivityWatch server."""
    from aw_client import ActivityWatchClient  # imported lazily to keep offline dev clean

    cfg = settings or load_settings()
    aw_cfg = cfg.get("activitywatch", {})
    time_cfg = cfg.get("time", {})

    host = str(aw_cfg.get("host", "127.0.0.1")).strip()
    port = int(aw_cfg.get("port", 5600))
    if host.lower() not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(
            f"Refusing non-local ActivityWatch host '{host}'. "
            "Only localhost (127.0.0.1, localhost, ::1) is allowed to protect window titles."
        )
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid ActivityWatch port: {port}")
    testing = bool(aw_cfg.get("testing", False))
    lookback_days = int(aw_cfg.get("lookback_days", 14))
    min_dur = float(aw_cfg.get("min_event_duration_sec", 1.0))
    day_boundary_hour = int(time_cfg.get("day_boundary_hour", 4))

    tz = get_local_tz()
    end_dt = end.astimezone(tz) if end is not None else datetime.now(tz)
    start_dt = start.astimezone(tz) if start is not None else end_dt - timedelta(days=lookback_days)

    try:
        client = ActivityWatchClient(
            client_name="aw-analyzer",
            host=host,
            port=port,
            testing=testing,
        )
    except SystemExit as exc:
        raise ConnectionError(
            "Another aw-analyzer client process is currently holding the ActivityWatch lock. "
            "Close the other instance and retry."
        ) from exc

    try:
        try:
            buckets = client.get_buckets()
        except Exception as exc:
            raise ConnectionError(
                f"Could not connect to local ActivityWatch server at http://{host}:{port}. "
                "Ensure ActivityWatch and awatcher are running, or use synthetic demo data."
            ) from exc

        window_bucket, afk_bucket = discover_buckets(buckets)
        window_events = client.get_events(window_bucket, start=start_dt, end=end_dt)
        afk_events = client.get_events(afk_bucket, start=start_dt, end=end_dt)
    finally:
        # aw-client's disconnect() does not close SingleInstance's lockfile handle.
        instance = getattr(client, "instance", None)
        lock_fp = getattr(instance, "fp", None)
        if lock_fp is not None and not lock_fp.closed:
            lock_fp.close()

    return remove_afk_time(
        _events_to_window_df(window_events),
        _events_to_afk_df(afk_events),
        day_boundary_hour=day_boundary_hour,
        min_event_duration_sec=min_dur,
        target_tz=tz,
    )


# ---------------------------------------------------------------------------
# Synthetic Demo Data Generator (used for all development, tests, and demos)
# ---------------------------------------------------------------------------

_CODING_ITEMS = [
    ("code", "pipeline.py - aw_analyzer - Visual Studio Code"),
    ("code", "features.py - aw_analyzer - Visual Studio Code"),
    ("code", "models.py - aw_analyzer - Visual Studio Code"),
    ("konsole", "pytest tests/ - konsole"),
    ("konsole", "git status - konsole"),
    ("firefox", "scikit-learn clustering guide — Mozilla Firefox"),
    ("firefox", "pandas Documentation — Mozilla Firefox"),
    ("firefox", "aw_analyzer PR review - GitHub — Mozilla Firefox"),
]

_DOCS_ITEMS = [
    ("obsidian", "hackathon_pitch.md - Obsidian"),
    ("obsidian", "architecture_notes.md - Obsidian"),
    ("libreoffice", "demo_deck.odp - LibreOffice Impress"),
    ("okular", "time_series_notes.pdf - Okular"),
]

_COMMS_ITEMS = [
    ("slack", "#hackathon-team - Slack"),
    ("discord", "General - Study Group - Discord"),
    ("thunderbird", "Inbox - Mozilla Thunderbird"),
]

_BROWSING_ITEMS = [
    ("firefox", "KDE Plasma documentation — Mozilla Firefox"),
    ("firefox", "SQLite indexing overview — Mozilla Firefox"),
    ("dolphin", "Projects - Dolphin"),
]

_DISTRACTION_ITEMS = [
    ("firefox", "Mechanical Keyboard Build - YouTube — Mozilla Firefox"),
    ("firefox", "r/programming top posts - Reddit — Mozilla Firefox"),
    ("firefox", "Tech News Feed - X.com — Mozilla Firefox"),
    ("vlc", "concert_clip.mp4 - VLC"),
]


def _append_window_event(
    rows: list[dict[str, Any]],
    start: datetime,
    duration_sec: float,
    app: str,
    title: str,
) -> datetime:
    rows.append(
        {
            "timestamp": start,
            "duration_sec": float(duration_sec),
            "app": app,
            "title": title,
        }
    )
    return start + timedelta(seconds=duration_sec)


def generate_synthetic_raw_events(
    *,
    days: int = 14,
    end_date: date = date(2026, 12, 27),
    seed: int = 42,
    tz: tzinfo = timezone.utc,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic synthetic `(window_events_df, afk_events_df)`.

    Includes:
    - Deep coding & docs sessions
    - Fragmented communication blocks
    - 10+ minute distraction blocks frequently triggered after Slack/Discord
    - AFK idle gaps (including window events that straddle AFK intervals)
    - Late-night work crossing midnight before 04:00 local time
    - One unusually fragmented day and one marathon late-night crunch day
    """
    rng = random.Random(seed)
    window_rows: list[dict[str, Any]] = []
    afk_rows: list[dict[str, Any]] = []

    start_date = end_date - timedelta(days=days - 1)
    chaotic_day_idx = max(0, days - 3)
    crunch_day_idx = max(0, days - 6)

    for day_idx in range(days):
        day = start_date + timedelta(days=day_idx)
        is_weekend = day.weekday() >= 5
        is_chaotic = day_idx == chaotic_day_idx
        is_crunch = day_idx == crunch_day_idx

        if is_chaotic:
            start_hour = 11
            session_specs = [
                (11, 20, "chaotic"),
                (12, 10, "chaotic"),
                (13, 45, "distraction_heavy"),
                (15, 30, "chaotic"),
                (17, 15, "distraction_heavy"),
                (21, 0, "chaotic"),
            ]
        elif is_crunch:
            start_hour = 9
            session_specs = [
                (start_hour, 0, "deep"),
                (11, 30, "deep"),
                (14, 0, "deep"),
                (16, 30, "docs"),
                (20, 0, "deep"),
                (23, 0, "late_night"),
            ]
        elif is_weekend:
            session_specs = [
                (11, rng.randint(0, 30), "docs"),
                (14, rng.randint(0, 30), "distraction_heavy"),
                (20, rng.randint(15, 45), "deep"),
            ]
        else:
            start_h = rng.choice([9, 9, 10])
            session_specs = [
                (start_h, rng.randint(0, 20), "deep"),
                (11, rng.randint(30, 50), "comms_mixed"),
                (14, rng.randint(0, 20), "deep"),
                (16, rng.randint(15, 40), "docs"),
                (20, rng.randint(30, 55), "comms_mixed"),
            ]
            # Occasional late-night session crossing midnight (before 04:00 -> same workday).
            if day_idx % 4 == 0:
                session_specs.append((23, 40, "late_night"))

        prev_afk_end: datetime | None = None
        for hour, minute, mode in session_specs:
            # Put late-night sessions starting right before midnight so they cross into 00:00–02:00.
            s_start = datetime.combine(day, time(hour, minute), tzinfo=tz)
            if prev_afk_end is not None and s_start > prev_afk_end:
                afk_rows.append(
                    {
                        "timestamp": prev_afk_end,
                        "duration_sec": (s_start - prev_afk_end).total_seconds(),
                        "status": "afk",
                    }
                )

            cursor = s_start
            session_start = cursor

            if mode == "deep":
                for _ in range(rng.randint(3, 5)):
                    app, title = rng.choice(_CODING_ITEMS)
                    dur = rng.randint(420, 1200)  # 7–20 min stretches
                    cursor = _append_window_event(window_rows, cursor, dur, app, title)
                # Occasional quick Slack check before returning or getting distracted.
                if rng.random() < 0.45:
                    app, title = _COMMS_ITEMS[0]
                    cursor = _append_window_event(window_rows, cursor, rng.randint(60, 180), app, title)

            elif mode == "docs":
                for _ in range(rng.randint(2, 4)):
                    pool = _DOCS_ITEMS if rng.random() < 0.75 else _BROWSING_ITEMS
                    app, title = rng.choice(pool)
                    cursor = _append_window_event(window_rows, cursor, rng.randint(300, 900), app, title)

            elif mode == "comms_mixed":
                # Frequent trigger pattern: Slack/Discord -> 12–22 min distraction block.
                for _ in range(rng.randint(2, 3)):
                    c_app, c_title = rng.choice(_COMMS_ITEMS[:2])
                    cursor = _append_window_event(window_rows, cursor, rng.randint(90, 240), c_app, c_title)
                    if rng.random() < 0.70:
                        d_app, d_title = rng.choice(_DISTRACTION_ITEMS)
                        cursor = _append_window_event(window_rows, cursor, rng.randint(720, 1320), d_app, d_title)
                    else:
                        b_app, b_title = rng.choice(_BROWSING_ITEMS)
                        cursor = _append_window_event(window_rows, cursor, rng.randint(180, 420), b_app, b_title)

            elif mode == "distraction_heavy":
                c_app, c_title = _COMMS_ITEMS[1]
                cursor = _append_window_event(window_rows, cursor, rng.randint(120, 240), c_app, c_title)
                for _ in range(rng.randint(2, 3)):
                    d_app, d_title = rng.choice(_DISTRACTION_ITEMS)
                    cursor = _append_window_event(window_rows, cursor, rng.randint(720, 1500), d_app, d_title)

            elif mode == "chaotic":
                # Rapid context switching across apps every 25–75 seconds.
                all_items = _CODING_ITEMS + _COMMS_ITEMS + _BROWSING_ITEMS + _DISTRACTION_ITEMS[:2]
                for _ in range(rng.randint(18, 28)):
                    app, title = rng.choice(all_items)
                    cursor = _append_window_event(window_rows, cursor, rng.randint(25, 75), app, title)

            elif mode == "late_night":
                # Spans past midnight into 00:30–02:00 (still same workday under 04:00 boundary).
                for _ in range(rng.randint(3, 5)):
                    app, title = rng.choice(_CODING_ITEMS)
                    cursor = _append_window_event(window_rows, cursor, rng.randint(600, 1200), app, title)

            session_end = cursor

            # Inject a realistic mid-session AFK break on selected sessions to exercise splitting.
            total_len = (session_end - session_start).total_seconds()
            if total_len > 2400 and rng.random() < 0.35:
                gap_start = session_start + timedelta(seconds=total_len * 0.45)
                gap_dur = rng.randint(360, 600)  # 6–10 min AFK gap
                gap_end = gap_start + timedelta(seconds=gap_dur)
                if gap_end < session_end:
                    afk_rows.append(
                        {
                            "timestamp": session_start,
                            "duration_sec": (gap_start - session_start).total_seconds(),
                            "status": "not-afk",
                        }
                    )
                    afk_rows.append(
                        {
                            "timestamp": gap_start,
                            "duration_sec": float(gap_dur),
                            "status": "afk",
                        }
                    )
                    afk_rows.append(
                        {
                            "timestamp": gap_end,
                            "duration_sec": (session_end - gap_end).total_seconds(),
                            "status": "not-afk",
                        }
                    )
                else:
                    afk_rows.append(
                        {
                            "timestamp": session_start,
                            "duration_sec": total_len,
                            "status": "not-afk",
                        }
                    )
            else:
                afk_rows.append(
                    {
                        "timestamp": session_start,
                        "duration_sec": total_len,
                        "status": "not-afk",
                    }
                )

            prev_afk_end = session_end

    window_df = pd.DataFrame(window_rows, columns=WINDOW_COLUMNS)
    afk_df = pd.DataFrame(afk_rows, columns=AFK_COLUMNS)
    return window_df, afk_df


def generate_synthetic_data(
    *,
    days: int = 14,
    end_date: date = date(2026, 12, 27),
    seed: int = 42,
    day_boundary_hour: int = 4,
    min_event_duration_sec: float = 1.0,
    tz: tzinfo = timezone.utc,
) -> pd.DataFrame:
    """Generate synthetic events and run them through the real AFK subtraction pipeline."""
    window_df, afk_df = generate_synthetic_raw_events(
        days=days,
        end_date=end_date,
        seed=seed,
        tz=tz,
    )
    return remove_afk_time(
        window_df,
        afk_df,
        day_boundary_hour=day_boundary_hour,
        min_event_duration_sec=min_event_duration_sec,
        target_tz=tz,
    )
