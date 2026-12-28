"""Unit tests for M2 (aw_analyzer.categorize) using synthetic data only."""

from pathlib import Path
import sys

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aw_analyzer.categorize import (
    categorize_events,
    deduplicate_labelled_titles,
    load_category_rules,
    load_ml_confidence_threshold,
    train_title_classifier,
)
from aw_analyzer.collect import generate_synthetic_data


def _synthetic_labels_df() -> pd.DataFrame:
    """Create synthetic labelled window titles across 3 distinct categories."""
    rows = [
        # Coding
        ("python async await debugging", "Coding"),
        ("unit test fixture refactor", "Coding"),
        ("docker compose backend build", "Coding"),
        ("sql query optimization index", "Coding"),
        ("rest api endpoint schema", "Coding"),
        ("merge conflict git rebase", "Coding"),
        ("typescript react state hook", "Coding"),
        ("algorithm binary search tree", "Coding"),
        # Docs & Writing
        ("quarterly project roadmap draft", "Docs & Writing"),
        ("meeting minutes architecture review", "Docs & Writing"),
        ("hackathon pitch deck outline", "Docs & Writing"),
        ("thesis chapter literature notes", "Docs & Writing"),
        ("user manual onboarding guide", "Docs & Writing"),
        ("product requirements memo draft", "Docs & Writing"),
        ("sprint retrospective summary doc", "Docs & Writing"),
        ("weekly status report document", "Docs & Writing"),
        # Media / Entertainment
        ("funny cat compilation video", "Media / Entertainment"),
        ("gaming livestream finals replay", "Media / Entertainment"),
        ("movie trailer official teaser", "Media / Entertainment"),
        ("standup comedy clip highlight", "Media / Entertainment"),
        ("music festival live concert", "Media / Entertainment"),
        ("sports highlights weekend match", "Media / Entertainment"),
        ("cooking show street food episode", "Media / Entertainment"),
        ("podcast interview entertainment show", "Media / Entertainment"),
    ]
    return pd.DataFrame(rows, columns=["title", "category"])


def test_rules_priority_and_browser_disambiguation():
    events = pd.DataFrame(
        [
            {"app": "firefox", "title": "Python Tutorial - YouTube — Mozilla Firefox"},
            {"app": "firefox", "title": "aw_analyzer - GitHub — Mozilla Firefox"},
            {"app": "firefox", "title": "KDE Plasma overview — Mozilla Firefox"},
            {"app": "code", "title": "main.py - Visual Studio Code"},
            {"app": "mysteryapp", "title": ""},
        ]
    )

    result = categorize_events(events)
    assert result["category"].tolist() == [
        "Media / Entertainment",
        "Coding",
        "Research / Browsing",
        "Coding",
        "Uncategorized",
    ]
    assert result["focus_group"].tolist() == [
        "distraction",
        "deep",
        "shallow",
        "deep",
        "neutral",
    ]
    assert result["match_source"].tolist() == ["rule", "rule", "rule", "rule", "default"]


def test_deduplicate_titles_before_split_prevents_leakage():
    base = _synthetic_labels_df()
    # Inject case/whitespace duplicates so naive splitting would leak identical titles.
    dupes = pd.DataFrame(
        [
            {"title": "  PYTHON   async await debugging  ", "category": "Coding"},
            {"title": "Quarterly Project Roadmap Draft", "category": "Docs & Writing"},
            {"title": "funny cat compilation video", "category": "Media / Entertainment"},
            {"title": "   ", "category": "Coding"},
        ]
    )
    with_dupes = pd.concat([base, dupes], ignore_index=True)

    deduped, removed = deduplicate_labelled_titles(with_dupes)
    assert removed == 3
    assert len(deduped) == len(base)
    assert deduped["_norm_title"].is_unique

    res = train_title_classifier(with_dupes, test_size=0.25, random_state=42)
    assert res.duplicates_removed == 3
    assert res.unique_count == len(base)
    assert res.train_size + res.test_size == len(base)
    assert res.stratified is True
    assert res.held_out_accuracy is not None
    assert 0.0 <= res.held_out_accuracy <= 1.0


def test_ml_fallback_runs_only_for_unmatched_events():
    labels = _synthetic_labels_df()
    clf = train_title_classifier(labels, test_size=0.25, random_state=42)
    assert clf.pipeline is not None

    events = pd.DataFrame(
        [
            # Rule hit should stay a rule hit even if title mentions writing/docs words.
            {"app": "code", "title": "pitch deck generator python script"},
            # Unmatched app & title should fall through to TF-IDF + LogisticRegression.
            {"app": "customapp", "title": "hackathon pitch outline draft"},
            {"app": "customapp", "title": "gaming livestream replay highlight"},
            {"app": "customapp", "title": "   "},
        ]
    )

    out = categorize_events(events, classifier=clf, confidence_threshold=0.4)
    assert out["match_source"].tolist() == ["rule", "ml", "ml", "default"]
    assert out["category"].iloc[0] == "Coding"
    assert out["category"].iloc[1] == "Docs & Writing"
    assert out["focus_group"].iloc[1] == "deep"
    assert out["category"].iloc[2] == "Media / Entertainment"
    assert out["focus_group"].iloc[2] == "distraction"
    assert out["category"].iloc[3] == "Uncategorized"


def test_ml_below_confidence_threshold_returns_uncategorized():
    labels = _synthetic_labels_df()
    clf = train_title_classifier(labels, test_size=0.25, random_state=42)
    assert clf.pipeline is not None

    # Verify default threshold loads from settings.yaml.
    configured_threshold = load_ml_confidence_threshold()
    assert 0.0 < configured_threshold < 1.0

    # Completely unseen words yield near-uniform ~0.33 probabilities across 3 classes,
    # which is well below the 0.55 threshold in settings.yaml.
    events = pd.DataFrame(
        [
            {"app": "customapp", "title": "zzqvxb unknown random gibberish"},
            {"app": "customapp", "title": "hackathon pitch deck outline"},
        ]
    )

    out = categorize_events(events, classifier=clf)
    assert out["category"].iloc[0] == "Uncategorized"
    assert out["focus_group"].iloc[0] == "neutral"
    assert out["match_source"].iloc[0] == "default"
    assert out["matched_rule"].iloc[0] == "default_low_confidence"

    # High threshold should abstain even when a prediction exists.
    strict_out = categorize_events(events, classifier=clf, confidence_threshold=0.99)
    assert (strict_out["category"] == "Uncategorized").all()
    assert (strict_out["matched_rule"] == "default_low_confidence").all()


def test_graceful_fallback_with_insufficient_labels():
    tiny = pd.DataFrame([{"title": "only one label", "category": "Coding"}])
    res = train_title_classifier(tiny)
    assert res.pipeline is None
    assert res.held_out_accuracy is None

    empty_res = train_title_classifier(pd.DataFrame(columns=["title", "category"]))
    assert empty_res.pipeline is None


def test_load_labels_csv_rejects_symlink(tmp_path):
    import pytest
    from aw_analyzer.categorize import load_labels_csv

    outside = tmp_path / "outside.csv"
    outside.write_text("title,category\nsynthetic,Coding\n", encoding="utf-8")
    link = tmp_path / "labels.csv"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        load_labels_csv(link)


def test_categorize_full_synthetic_dataset():
    events = generate_synthetic_data(days=14, seed=42)
    rules = load_category_rules()
    categorized = categorize_events(events, rules_config=rules)

    assert len(categorized) == len(events)
    assert "Uncategorized" not in categorized["category"].values
    assert set(["Coding", "Docs & Writing", "Communication", "Media / Entertainment"]).issubset(
        set(categorized["category"].unique())
    )
