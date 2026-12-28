"""M2: Categorize active window events locally (keyword rules -> TF-IDF + LogReg).

Privacy rule: all matching and training run strictly on localhost; never log or
print raw window titles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import yaml

from aw_analyzer.paths import ensure_user_files, get_bundled_config_dir

DEFAULT_CATEGORIES_PATH = get_bundled_config_dir() / "categories.yaml"
DEFAULT_SETTINGS_PATH = get_bundled_config_dir() / "settings.yaml"
DEFAULT_ML_CONFIDENCE_THRESHOLD = 0.55


def load_ml_confidence_threshold(path: Path | str | None = None) -> float:
    """Read categorize.ml_confidence_threshold from user settings or an explicit path."""
    settings_path = Path(path) if path is not None else ensure_user_files()["settings"]
    if not settings_path.exists():
        return DEFAULT_ML_CONFIDENCE_THRESHOLD
    with open(settings_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    return float(
        cfg.get("categorize", {}).get(
            "ml_confidence_threshold", DEFAULT_ML_CONFIDENCE_THRESHOLD
        )
    )


def normalize_title(title: Any) -> str:
    """Lowercase and collapse whitespace so duplicate titles match reliably."""
    if title is None or (isinstance(title, float) and pd.isna(title)):
        return ""
    return " ".join(str(title).lower().split())


def load_category_rules(path: Path | str | None = None) -> dict[str, Any]:
    """Load local keyword rules from the user app data folder or an explicit path."""
    target = Path(path) if path is not None else ensure_user_files()["categories"]
    with open(target, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _build_focus_group_map(rules_config: dict[str, Any]) -> dict[str, str]:
    """Map category names to their focus_group based on rules config."""
    mapping: dict[str, str] = {}
    for rule in rules_config.get("rules", []):
        cat = str(rule.get("category", "")).strip()
        fg = str(rule.get("focus_group", "neutral")).strip()
        if cat and cat not in mapping:
            mapping[cat] = fg
    default_cfg = rules_config.get("default", {})
    default_cat = str(default_cfg.get("category", "Uncategorized"))
    mapping.setdefault(default_cat, str(default_cfg.get("focus_group", "neutral")))
    return mapping


def _match_rule(
    app_lower: str,
    title_lower: str,
    rules: list[dict[str, Any]],
) -> tuple[str, str, str] | None:
    """Return (category, focus_group, rule_name) for the first matching rule."""
    for rule in rules:
        title_kws = [str(kw).lower() for kw in rule.get("title_keywords", []) if kw]
        app_kws = [str(kw).lower() for kw in rule.get("app_keywords", []) if kw]

        title_hit = any(kw in title_lower for kw in title_kws)
        app_hit = any(kw in app_lower for kw in app_kws)
        if title_hit or app_hit:
            return (
                str(rule.get("category", "Uncategorized")),
                str(rule.get("focus_group", "neutral")),
                str(rule.get("name", "unnamed_rule")),
            )
    return None


@dataclass
class TitleClassifierResult:
    """Trained fallback classifier and leakage-safe held-out evaluation metrics."""

    pipeline: Pipeline | None
    held_out_accuracy: float | None
    raw_count: int
    unique_count: int
    duplicates_removed: int
    train_size: int
    test_size: int
    stratified: bool


def deduplicate_labelled_titles(labels_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop empty titles and remove duplicate normalized titles before splitting.

    Keeping one row per unique normalized title guarantees the exact same title
    never appears in both the training set and the held-out test set.
    """
    if labels_df is None or labels_df.empty:
        return pd.DataFrame(columns=["title", "category", "_norm_title"]), 0

    cleaned = labels_df.copy()
    if "title" not in cleaned.columns or "category" not in cleaned.columns:
        raise ValueError("labels_df must contain 'title' and 'category' columns.")

    cleaned["_norm_title"] = cleaned["title"].map(normalize_title)
    cleaned["category"] = cleaned["category"].fillna("").astype(str).str.strip()
    cleaned = cleaned[(cleaned["_norm_title"] != "") & (cleaned["category"] != "")]

    before_dedup = len(cleaned)
    deduped = cleaned.drop_duplicates(subset=["_norm_title"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(deduped)
    return deduped, duplicates_removed


def _make_title_pipeline() -> Pipeline:
    """Build a compact local TF-IDF + Logistic Regression text classifier."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def train_title_classifier(
    labels_df: pd.DataFrame,
    *,
    test_size: float = 0.25,
    random_state: int = 42,
) -> TitleClassifierResult:
    """Train TF-IDF + Logistic Regression on deduplicated titles and report accuracy.

    1. Normalize and deduplicate titles *before* the train/test split.
    2. Evaluate honestly on the held-out test set.
    3. Refit on all unique labelled examples for runtime prediction on unmatched titles.
    """
    raw_count = 0 if labels_df is None else len(labels_df)
    deduped, duplicates_removed = deduplicate_labelled_titles(labels_df)
    unique_count = len(deduped)

    if unique_count < 2 or deduped["category"].nunique() < 2:
        return TitleClassifierResult(
            pipeline=None,
            held_out_accuracy=None,
            raw_count=raw_count,
            unique_count=unique_count,
            duplicates_removed=duplicates_removed,
            train_size=0,
            test_size=0,
            stratified=False,
        )

    X = deduped["_norm_title"]
    y = deduped["category"]

    n_classes = int(y.nunique())
    n_test = max(1, round(unique_count * test_size))
    can_stratify = bool((y.value_counts() >= 2).all() and n_test >= n_classes and (unique_count - n_test) >= n_classes)

    # Guarantee we leave at least 1 sample in train and 1 in test.
    if unique_count < 4:
        return TitleClassifierResult(
            pipeline=_make_title_pipeline().fit(X, y),
            held_out_accuracy=None,
            raw_count=raw_count,
            unique_count=unique_count,
            duplicates_removed=duplicates_removed,
            train_size=unique_count,
            test_size=0,
            stratified=False,
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )

    eval_pipe = _make_title_pipeline()
    eval_pipe.fit(X_train, y_train)
    preds = eval_pipe.predict(X_test)
    held_out_acc = float(accuracy_score(y_test, preds))

    # Refit on all unique labelled examples for categorizing unseen runtime titles.
    final_pipe = _make_title_pipeline()
    final_pipe.fit(X, y)

    return TitleClassifierResult(
        pipeline=final_pipe,
        held_out_accuracy=held_out_acc,
        raw_count=raw_count,
        unique_count=unique_count,
        duplicates_removed=duplicates_removed,
        train_size=len(X_train),
        test_size=len(X_test),
        stratified=can_stratify,
    )


MAX_LABELS_CSV_BYTES = 10 * 1024 * 1024


def load_labels_csv(path: Path | str) -> pd.DataFrame:
    """Load an optional local labelled-examples CSV (columns: title, category)."""
    csv_path = Path(path)
    if not csv_path.exists():
        return pd.DataFrame(columns=["title", "category"])
    if csv_path.is_symlink():
        raise ValueError("Refusing to read labels.csv from a symlink.")
    if csv_path.stat().st_size > MAX_LABELS_CSV_BYTES:
        raise ValueError(f"labels.csv exceeds maximum allowed size ({MAX_LABELS_CSV_BYTES} bytes).")
    return pd.read_csv(csv_path)


def categorize_events(
    events_df: pd.DataFrame,
    *,
    rules_config: dict[str, Any] | None = None,
    rules_path: Path | str | None = None,
    classifier: Pipeline | TitleClassifierResult | None = None,
    confidence_threshold: float | None = None,
    settings_path: Path | str | None = None,
) -> pd.DataFrame:
    """Assign category, focus_group, matched_rule, and match_source to each event.

    Order:
    1. Deterministic local keyword rules (first match wins).
    2. Optional TF-IDF + Logistic Regression fallback for unmatched non-empty titles,
       only when the highest predicted class probability >= confidence_threshold.
    3. Default category (`Uncategorized`, `neutral`).
    """
    cfg = rules_config if rules_config is not None else load_category_rules(rules_path)
    rules = cfg.get("rules", [])
    default_cfg = cfg.get("default", {})
    default_category = str(default_cfg.get("category", "Uncategorized"))
    default_focus = str(default_cfg.get("focus_group", "neutral"))
    focus_map = _build_focus_group_map(cfg)
    threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else load_ml_confidence_threshold(settings_path)
    )

    ml_pipe = classifier.pipeline if isinstance(classifier, TitleClassifierResult) else classifier

    out = events_df.copy()
    if out.empty:
        out["category"] = pd.Series(dtype="object")
        out["focus_group"] = pd.Series(dtype="object")
        out["matched_rule"] = pd.Series(dtype="object")
        out["match_source"] = pd.Series(dtype="object")
        return out

    categories: list[str] = []
    focus_groups: list[str] = []
    matched_rules: list[str] = []
    match_sources: list[str] = []
    unmatched_indices: list[int] = []
    unmatched_titles: list[str] = []

    apps = out["app"].fillna("").astype(str).tolist()
    titles = out["title"].fillna("").astype(str).tolist()

    for idx, (app, title) in enumerate(zip(apps, titles)):
        hit = _match_rule(app.lower(), title.lower(), rules)
        if hit is not None:
            cat, fg, rule_name = hit
            categories.append(cat)
            focus_groups.append(fg)
            matched_rules.append(rule_name)
            match_sources.append("rule")
        else:
            categories.append(default_category)
            focus_groups.append(default_focus)
            matched_rules.append("default")
            match_sources.append("default")
            norm = normalize_title(title)
            if norm:
                unmatched_indices.append(idx)
                unmatched_titles.append(norm)

    if ml_pipe is not None and unmatched_indices:
        if hasattr(ml_pipe, "predict_proba"):
            proba_matrix = ml_pipe.predict_proba(unmatched_titles)
            classes = ml_pipe.classes_
            for idx, probs in zip(unmatched_indices, proba_matrix):
                best_pos = int(probs.argmax())
                best_prob = float(probs[best_pos])
                if best_prob >= threshold:
                    cat_str = str(classes[best_pos])
                    categories[idx] = cat_str
                    focus_groups[idx] = focus_map.get(cat_str, default_focus)
                    matched_rules[idx] = "tfidf_logreg"
                    match_sources[idx] = "ml"
                else:
                    matched_rules[idx] = "default_low_confidence"
        else:
            predicted = ml_pipe.predict(unmatched_titles)
            for idx, pred_cat in zip(unmatched_indices, predicted):
                cat_str = str(pred_cat)
                categories[idx] = cat_str
                focus_groups[idx] = focus_map.get(cat_str, default_focus)
                matched_rules[idx] = "tfidf_logreg"
                match_sources[idx] = "ml"

    out["category"] = categories
    out["focus_group"] = focus_groups
    out["matched_rule"] = matched_rules
    out["match_source"] = match_sources
    return out
