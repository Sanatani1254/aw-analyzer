"""M4: Session clustering (KMeans k=3), unusual days (IsolationForest + MAD), and distraction triggers.

Privacy rule: never log or print raw window titles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from aw_analyzer.collect import load_settings
from aw_analyzer.paths import get_bundled_config_dir

DEFAULT_SETTINGS_PATH = get_bundled_config_dir() / "settings.yaml"

SESSION_CLUSTER_FEATURES = [
    "duration_min",
    "deep_work_ratio",
    "distraction_ratio",
    "switch_rate_per_min",
    "category_entropy",
    "focus_score",
]

DAILY_ANOMALY_FEATURES = [
    "active_minutes",
    "deep_work_ratio",
    "distraction_ratio",
    "switch_rate_per_hr",
    "after_hours_ratio",
    "first_active_hour",
    "last_active_hour",
    "category_entropy",
]

_FEATURE_LABELS: dict[str, tuple[str, str, str]] = {
    "active_minutes": ("active time", "min", "Longer"),
    "deep_work_ratio": ("deep work share", "%", "Higher"),
    "distraction_ratio": ("distraction share", "%", "Higher"),
    "switch_rate_per_hr": ("switch rate", "/hr", "Higher"),
    "after_hours_ratio": ("after-hours share", "%", "Higher"),
    "first_active_hour": ("start time", "h", "Later"),
    "last_active_hour": ("end time", "h", "Later"),
    "category_entropy": ("category fragmentation", "", "Higher"),
}

_LOWER_LABELS: dict[str, str] = {
    "active_minutes": "Shorter",
    "deep_work_ratio": "Lower",
    "distraction_ratio": "Lower",
    "switch_rate_per_hr": "Lower",
    "after_hours_ratio": "Lower",
    "first_active_hour": "Earlier",
    "last_active_hour": "Earlier",
    "category_entropy": "Lower",
}

TRIGGER_COLUMNS = [
    "app",
    "app_uses",
    "trigger_count",
    "trigger_rate",
    "total_distraction_min",
    "is_ranked",
    "rank",
]


def _assign_cluster_names(profiles: pd.DataFrame) -> dict[int, str]:
    """Generate distinct human-readable names from cluster centroid profiles."""
    if profiles.empty:
        return {}

    remaining = set(profiles["cluster_id"].astype(int).tolist())
    names: dict[int, str] = {}

    # 1. Highest deep_work_ratio (tie-break: focus_score) -> Deep Focus
    deep_row = profiles.sort_values(
        ["deep_work_ratio", "focus_score"], ascending=[False, False]
    ).iloc[0]
    deep_id = int(deep_row["cluster_id"])
    names[deep_id] = "Deep Focus"
    remaining.discard(deep_id)

    # 2. Among remaining, pick highest distraction_ratio -> Distraction / Break
    if remaining:
        rem_df = profiles[profiles["cluster_id"].isin(remaining)]
        dist_row = rem_df.sort_values(
            ["distraction_ratio", "focus_score"], ascending=[False, True]
        ).iloc[0]
        dist_id = int(dist_row["cluster_id"])
        names[dist_id] = "Distraction / Break"
        remaining.discard(dist_id)

    # 3. Remaining cluster -> Fragmented Switching or Mixed / Shallow
    for cid in sorted(remaining):
        row = profiles[profiles["cluster_id"] == cid].iloc[0]
        if float(row["switch_rate_per_min"]) >= 0.4:
            names[cid] = "Fragmented Switching"
        else:
            names[cid] = "Mixed / Shallow"

    # Guard against any edge-case >3 clusters.
    used = set(names.values())
    for cid in sorted(profiles["cluster_id"].astype(int).tolist()):
        if cid not in names:
            label = f"Pattern {cid + 1}"
            while label in used:
                label += " *"
            names[cid] = label
            used.add(label)

    return names


def cluster_sessions(
    sessions_df: pd.DataFrame,
    *,
    n_clusters: int = 3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster sessions with StandardScaler + KMeans(k=3) and readable labels.

    Returns `(clustered_sessions_df, cluster_profiles_df)`.
    """
    if sessions_df is None or sessions_df.empty:
        out = pd.DataFrame(columns=[] if sessions_df is None else list(sessions_df.columns))
        out["cluster_id"] = pd.Series(dtype="int64")
        out["cluster_label"] = pd.Series(dtype="object")
        return out, pd.DataFrame()

    out = sessions_df.copy().reset_index(drop=True)
    if len(out) < n_clusters:
        out["cluster_id"] = -1
        out["cluster_label"] = "Insufficient Data"
        return out, pd.DataFrame()

    share_cols = sorted(c for c in out.columns if c.startswith("share_"))
    feature_cols = [c for c in SESSION_CLUSTER_FEATURES if c in out.columns] + share_cols
    X = out[feature_cols].fillna(0.0).astype(float).to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    cluster_ids = kmeans.fit_predict(X_scaled)
    out["cluster_id"] = cluster_ids.astype(int)

    profiles = (
        out.groupby("cluster_id", as_index=False)
        .agg(
            session_count=("session_id", "count"),
            avg_duration_min=("duration_min", "mean"),
            deep_work_ratio=("deep_work_ratio", "mean"),
            distraction_ratio=("distraction_ratio", "mean"),
            switch_rate_per_min=("switch_rate_per_min", "mean"),
            focus_score=("focus_score", "mean"),
        )
        .sort_values("cluster_id")
        .reset_index(drop=True)
    )

    label_map = _assign_cluster_names(profiles)
    profiles["cluster_label"] = profiles["cluster_id"].map(label_map)
    out["cluster_label"] = out["cluster_id"].map(label_map)

    profiles = profiles[
        [
            "cluster_id",
            "cluster_label",
            "session_count",
            "avg_duration_min",
            "deep_work_ratio",
            "distraction_ratio",
            "switch_rate_per_min",
            "focus_score",
        ]
    ].sort_values("focus_score", ascending=False).reset_index(drop=True)
    return out, profiles


def _format_feature_value(feature: str, value: float) -> str:
    _, unit, _ = _FEATURE_LABELS.get(feature, (feature, "", "Higher"))
    if unit == "%":
        return f"{value * 100:.0f}%"
    if unit:
        return f"{value:.1f}{unit}"
    return f"{value:.2f}"


def compute_mad_z_scores(values: pd.Series) -> tuple[float, float, pd.Series]:
    """Compute (median, MAD, modified_z_scores) using constant 0.6745.

    When MAD == 0 (more than half the days share the exact same value), z-score
    is 0.0 for values equal to the median and falls back to std-based scaling
    only when spread exists so non-varying columns never trigger false reasons.
    """
    arr = values.astype(float)
    median = float(arr.median())
    abs_dev = (arr - median).abs()
    mad = float(abs_dev.median())

    if mad > 1e-12:
        z = 0.6745 * (arr - median) / mad
    else:
        std = float(arr.std(ddof=0))
        if std > 1e-12:
            z = (arr - median) / std
        else:
            z = pd.Series(np.zeros(len(arr), dtype=float), index=arr.index)
    return median, mad, z


def detect_anomalous_days(
    daily_df: pd.DataFrame,
    *,
    contamination: float = 0.15,
    min_days: int = 7,
    mad_z_threshold: float = 2.0,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flag unusual days using IsolationForest and explain them with median/MAD z-scores.

    Returns `(daily_with_anomalies_df, metadata)`.
    """
    if daily_df is None or daily_df.empty:
        out = pd.DataFrame(columns=[] if daily_df is None else list(daily_df.columns))
        out["is_unusual"] = pd.Series(dtype="bool")
        out["anomaly_score"] = pd.Series(dtype="float64")
        out["anomaly_reasons"] = pd.Series(dtype="object")
        return out, {"baseline_reliable": False, "day_count": 0, "min_days": min_days}

    out = daily_df.copy().reset_index(drop=True)
    day_count = len(out)

    if day_count < min_days:
        out["is_unusual"] = False
        out["anomaly_score"] = 0.0
        out["anomaly_reasons"] = "Insufficient history for anomaly baseline"
        return out, {"baseline_reliable": False, "day_count": day_count, "min_days": min_days}

    feature_cols = [c for c in DAILY_ANOMALY_FEATURES if c in out.columns]
    X = out[feature_cols].fillna(0.0).astype(float).to_numpy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(contamination=contamination, random_state=random_state)
    preds = model.fit_predict(X_scaled)
    # Negate decision_function so higher score = more unusual.
    scores = -model.decision_function(X_scaled)

    out["is_unusual"] = preds == -1
    out["anomaly_score"] = scores.astype(float)

    # Compute median/MAD stats per feature for plain-English explanations.
    stats: dict[str, tuple[float, pd.Series]] = {}
    for col in feature_cols:
        median, _mad, z_scores = compute_mad_z_scores(out[col].fillna(0.0))
        stats[col] = (median, z_scores)

    reasons_list: list[str] = []
    for idx in range(day_count):
        if not bool(out["is_unusual"].iloc[idx]):
            reasons_list.append("")
            continue

        deviations: list[tuple[float, str]] = []
        for col in feature_cols:
            median, z_scores = stats[col]
            z = float(z_scores.iloc[idx])
            val = float(out[col].iloc[idx])
            label, _unit, high_word = _FEATURE_LABELS.get(col, (col, "", "Higher"))
            low_word = _LOWER_LABELS.get(col, "Lower")
            direction = high_word if z >= 0 else low_word
            val_txt = _format_feature_value(col, val)
            med_txt = _format_feature_value(col, median)
            text = f"{direction} {label} ({val_txt} vs median {med_txt}, {z:+.1f} MAD-z)"
            deviations.append((abs(z), text))

        deviations.sort(key=lambda item: item[0], reverse=True)
        strong = [txt for mag, txt in deviations if mag >= mad_z_threshold][:3]
        if not strong:
            strong = [deviations[0][1]] if deviations else ["Unusual overall combination"]
        reasons_list.append("; ".join(strong))

    out["anomaly_reasons"] = reasons_list
    return out, {"baseline_reliable": True, "day_count": day_count, "min_days": min_days}


def find_distraction_triggers(
    sessionized_events_df: pd.DataFrame,
    *,
    distraction_block_min: float = 10.0,
    min_app_uses: int = 5,
) -> pd.DataFrame:
    """Find non-distraction apps that immediately precede 10+ min distraction blocks.

    Counts contiguous app runs (`app_uses`) within each session so spending several
    consecutive events in the same app counts as one use. Ranks by `trigger_rate`
    (`trigger_count / app_uses`) **only** for apps with `app_uses >= min_app_uses`.
    """
    if sessionized_events_df is None or sessionized_events_df.empty:
        return pd.DataFrame(columns=TRIGGER_COLUMNS)

    df = sessionized_events_df.sort_values(["session_id", "timestamp"]).reset_index(drop=True)
    threshold_sec = float(distraction_block_min) * 60.0

    app_uses: dict[str, int] = {}
    trigger_count: dict[str, int] = {}
    trigger_min: dict[str, float] = {}

    for _session_id, group in df.groupby("session_id", sort=True):
        rows = list(group.itertuples(index=False))
        n = len(rows)
        i = 0
        prev_non_distraction_app: str | None = None

        while i < n:
            fg = str(rows[i].focus_group).lower()
            if fg == "distraction":
                # Collapse contiguous distraction events (even across apps) into one block.
                block_sec = 0.0
                while i < n and str(rows[i].focus_group).lower() == "distraction":
                    block_sec += float(rows[i].duration_sec)
                    i += 1
                if block_sec >= threshold_sec and prev_non_distraction_app is not None:
                    trigger_count[prev_non_distraction_app] = (
                        trigger_count.get(prev_non_distraction_app, 0) + 1
                    )
                    trigger_min[prev_non_distraction_app] = (
                        trigger_min.get(prev_non_distraction_app, 0.0) + block_sec / 60.0
                    )
                # Reset so a second distraction block without returning to work isn't double-credited.
                prev_non_distraction_app = None
            else:
                # Collapse contiguous events of the same non-distraction app into one use.
                app = str(rows[i].app)
                while (
                    i < n
                    and str(rows[i].focus_group).lower() != "distraction"
                    and str(rows[i].app) == app
                ):
                    i += 1
                app_uses[app] = app_uses.get(app, 0) + 1
                prev_non_distraction_app = app

    if not app_uses:
        return pd.DataFrame(columns=TRIGGER_COLUMNS)

    records: list[dict[str, Any]] = []
    for app, uses in app_uses.items():
        count = trigger_count.get(app, 0)
        rate = count / uses if uses > 0 else 0.0
        records.append(
            {
                "app": app,
                "app_uses": int(uses),
                "trigger_count": int(count),
                "trigger_rate": float(rate),
                "total_distraction_min": float(trigger_min.get(app, 0.0)),
                "is_ranked": bool(uses >= min_app_uses),
            }
        )

    result = pd.DataFrame(records)
    # Ranked apps (>= min_app_uses) come first by trigger_rate desc, then trigger_count desc.
    # Unranked apps follow sorted by trigger_count desc, app_uses desc.
    result = result.sort_values(
        ["is_ranked", "trigger_rate", "trigger_count", "total_distraction_min", "app"],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)

    ranks: list[int | None] = []
    next_rank = 1
    for is_ranked in result["is_ranked"]:
        if is_ranked:
            ranks.append(next_rank)
            next_rank += 1
        else:
            ranks.append(None)
    result["rank"] = pd.Series(ranks, dtype="Int64")
    return result[TRIGGER_COLUMNS]


def run_models(
    sessionized_events_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    *,
    settings: dict[str, Any] | None = None,
    settings_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run all M4 models using thresholds from config/settings.yaml."""
    cfg = settings if settings is not None else load_settings(settings_path)
    m_cfg = cfg.get("models", {})

    clustered_sessions, cluster_profiles = cluster_sessions(
        sessions_df,
        n_clusters=int(m_cfg.get("n_clusters", 3)),
        random_state=int(m_cfg.get("random_state", 42)),
    )
    anomalous_days, anomaly_meta = detect_anomalous_days(
        daily_df,
        contamination=float(m_cfg.get("anomaly_contamination", 0.15)),
        min_days=int(m_cfg.get("min_days_for_anomaly", 7)),
        mad_z_threshold=float(m_cfg.get("mad_z_threshold", 2.0)),
        random_state=int(m_cfg.get("random_state", 42)),
    )
    triggers_df = find_distraction_triggers(
        sessionized_events_df,
        distraction_block_min=float(m_cfg.get("distraction_block_min", 10.0)),
        min_app_uses=int(m_cfg.get("min_trigger_app_uses", 5)),
    )

    return {
        "sessions": clustered_sessions,
        "cluster_profiles": cluster_profiles,
        "daily": anomalous_days,
        "anomaly_meta": anomaly_meta,
        "triggers": triggers_df,
    }
