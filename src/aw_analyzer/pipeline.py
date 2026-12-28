"""M5: In-memory pipeline wiring collect -> categorize -> features -> models.

Privacy rules:
- Defaults to synthetic demo data (`source="demo"`).
- Live ActivityWatch is queried ONLY when `source="live"` is explicitly passed.
- No processed-data cache is written to disk.
- Window titles are never printed or returned to dashboard display views.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from aw_analyzer.categorize import (
    DEFAULT_CATEGORIES_PATH,
    TitleClassifierResult,
    categorize_events,
    load_category_rules,
    load_labels_csv,
    train_title_classifier,
)
from aw_analyzer.collect import (
    DEFAULT_SETTINGS_PATH,
    fetch_live_events,
    generate_synthetic_data,
    load_settings,
)
from aw_analyzer.features import build_features
from aw_analyzer.models import run_models
from aw_analyzer.paths import ensure_user_files, get_user_data_dir


def run_pipeline(
    *,
    source: str = "demo",
    start: datetime | None = None,
    end: datetime | None = None,
    days: int | None = None,
    settings_path: Path | str | None = None,
    rules_path: Path | str | None = None,
) -> dict[str, Any]:
    """Execute the full local pipeline in memory and return display-safe DataFrames.

    Parameters
    ----------
    source:
        `"demo"` (default) generates synthetic events without touching ActivityWatch
        or any local `labels.csv`. `"live"` fetches from the local ActivityWatch
        server (KDE Plasma / `awatcher`) and optionally trains the local ML fallback
        if `labels.csv` exists in the user app data folder.
    """
    if source not in {"demo", "live"}:
        raise ValueError(f"Unsupported source '{source}'. Expected 'demo' or 'live'.")

    user_files = ensure_user_files()
    effective_settings_path = Path(settings_path) if settings_path is not None else user_files["settings"]
    effective_rules_path = Path(rules_path) if rules_path is not None else user_files["categories"]

    cfg = load_settings(effective_settings_path)
    rules_cfg = load_category_rules(effective_rules_path)
    lookback_days = int(days if days is not None else cfg.get("activitywatch", {}).get("lookback_days", 14))
    day_boundary_hour = int(cfg.get("time", {}).get("day_boundary_hour", 4))
    min_dur = float(cfg.get("activitywatch", {}).get("min_event_duration_sec", 1.0))

    ml_result: TitleClassifierResult | None = None

    if source == "demo":
        raw_events = generate_synthetic_data(
            days=lookback_days,
            day_boundary_hour=day_boundary_hour,
            min_event_duration_sec=min_dur,
        )
    else:
        raw_events = fetch_live_events(start=start, end=end, settings=cfg)
        cat_cfg = cfg.get("categorize", {})
        labels_rel = cat_cfg.get("labels_csv")
        if labels_rel:
            labels_path = Path(labels_rel)
            if not labels_path.is_absolute():
                labels_path = get_user_data_dir() / labels_path
            labels_df = load_labels_csv(labels_path)
            if not labels_df.empty:
                ml_result = train_title_classifier(
                    labels_df,
                    test_size=float(cat_cfg.get("test_size", 0.25)),
                    random_state=int(cat_cfg.get("random_state", 42)),
                )

    categorized = categorize_events(
        raw_events,
        rules_config=rules_cfg,
        classifier=ml_result,
        settings_path=effective_settings_path,
    )

    sessionized_events, sessions_df, daily_df = build_features(categorized, settings=cfg)
    model_outputs = run_models(sessionized_events, sessions_df, daily_df, settings=cfg)

    # Strip raw window titles before returning data toward the dashboard layer.
    safe_events = (
        sessionized_events.drop(columns=["title"], errors="ignore")
        if not sessionized_events.empty
        else sessionized_events
    )

    return {
        "source": source,
        "events": safe_events,
        "sessions": model_outputs["sessions"],
        "cluster_profiles": model_outputs["cluster_profiles"],
        "daily": model_outputs["daily"],
        "anomaly_meta": model_outputs["anomaly_meta"],
        "triggers": model_outputs["triggers"],
        "ml_metrics": {
            "held_out_accuracy": ml_result.held_out_accuracy if ml_result else None,
            "unique_count": ml_result.unique_count if ml_result else 0,
            "duplicates_removed": ml_result.duplicates_removed if ml_result else 0,
            "train_size": ml_result.train_size if ml_result else 0,
            "test_size": ml_result.test_size if ml_result else 0,
        },
        "settings": cfg,
    }


def filter_result_by_date(
    result: dict[str, Any],
    start_date: date,
    end_date: date,
) -> dict[str, Any]:
    """Filter pipeline output DataFrames in memory to [start_date, end_date]."""
    def _clip(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty or "date" not in df.columns:
            return df
        return df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()

    filtered = dict(result)
    filtered["events"] = _clip(result["events"])
    filtered["sessions"] = _clip(result["sessions"])
    filtered["daily"] = _clip(result["daily"])
    return filtered
