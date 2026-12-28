"""Unit tests for pipeline orchestration and mocked live-mode safeguards."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aw_analyzer.collect import fetch_live_events
from aw_analyzer.pipeline import filter_result_by_date, run_pipeline


def test_demo_pipeline_never_calls_live_and_strips_titles():
    with patch("aw_analyzer.pipeline.fetch_live_events") as mock_live, patch(
        "aw_analyzer.pipeline.load_labels_csv"
    ) as mock_labels:
        res = run_pipeline(source="demo")

    mock_live.assert_not_called()
    mock_labels.assert_not_called()
    assert res["source"] == "demo"
    assert "title" not in res["events"].columns
    assert res["events"]["timestamp"].dtype == res["events"]["end_timestamp"].dtype


def test_live_pipeline_strips_titles_when_mocked():
    from aw_core.models import Event

    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    fake_client = MagicMock()
    fake_client.instance.fp.closed = False
    fake_client.get_buckets.return_value = {
        "awatcher-window_kde": {"type": "currentwindow", "client": "awatcher", "hostname": "kde"},
        "awatcher-afk_kde": {"type": "afkstatus", "client": "awatcher", "hostname": "kde"},
    }
    fake_client.get_events.side_effect = [
        [Event(timestamp=now, duration=timedelta(minutes=20), data={"app": "code", "title": "secret.py"})],
        [Event(timestamp=now, duration=timedelta(minutes=20), data={"status": "not-afk"})],
    ]

    with patch("aw_client.ActivityWatchClient", return_value=fake_client):
        res = run_pipeline(source="live")

    fake_client.instance.fp.close.assert_called_once()
    assert res["source"] == "live"
    assert len(res["events"]) == 1
    assert "title" not in res["events"].columns


def test_fetch_live_events_converts_lock_system_exit_to_connection_error():
    with patch("aw_client.ActivityWatchClient", side_effect=SystemExit(-1)):
        with pytest.raises(ConnectionError, match="holding the ActivityWatch lock"):
            fetch_live_events()


def test_filter_result_by_date_handles_empty_window():
    res = run_pipeline(source="demo")
    clipped = filter_result_by_date(res, date(2020, 1, 1), date(2020, 1, 2))
    assert clipped["events"].empty
    assert clipped["sessions"].empty
    assert clipped["daily"].empty
