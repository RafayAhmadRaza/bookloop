from datetime import datetime, timezone, timedelta
from types import SimpleNamespace


import pytest

from bookloop.data.monitoring import MonitoringStore


@pytest.fixture
def monitoring_store(tmp_path):
    return MonitoringStore(tmp_path / "monitoring.sqlite3")


def test_record_request(monitoring_store):
    monitoring_store.record_request(
        method="get",
        endpoint="/recommendations/{user_id}",
        status_code=200,
        duration_ms=42.5,
    )

    events = monitoring_store.get_request_events()

    assert len(events) == 1
    assert events[0]["method"] == "GET"
    assert events[0]["endpoint"] == "/recommendations/{user_id}"
    assert events[0]["status_code"] == 200
    assert events[0]["duration_ms"] == 42.5
    assert events[0]["created_at"]


def test_record_multiple_requests(monitoring_store):
    monitoring_store.record_request(
        "GET", "/health", 200, 5.0
    )
    monitoring_store.record_request(
        "POST", "/recommendations/storygraph/upload", 413, 12.0
    )

    events = monitoring_store.get_request_events()

    assert len(events) == 2
    assert events[0]["method"] == "GET"
    assert events[1]["status_code"] == 413


def test_request_events_persist_after_reopening(tmp_path):
    db_path = tmp_path / "monitoring.sqlite3"

    first_store = MonitoringStore(db_path)
    first_store.record_request(
        "GET", "/health", 200, 5.0
    )

    second_store = MonitoringStore(db_path)

    assert len(second_store.get_request_events()) == 1


@pytest.mark.parametrize(
    "method, endpoint, status_code, duration_ms",
    [
        ("", "/health", 200, 5.0),
        ("GET", "", 200, 5.0),
        ("GET", "/health", 99, 5.0),
        ("GET", "/health", 600, 5.0),
        ("GET", "/health", 200, -1.0),
        ("GET", "/health", 200, float("nan")),
        ("GET", "/health", 200, float("inf")),
    ],
)
def test_invalid_request_metrics_are_rejected(
    monitoring_store,
    method,
    endpoint,
    status_code,
    duration_ms,
):
    with pytest.raises(ValueError):
        monitoring_store.record_request(
            method,
            endpoint,
            status_code,
            duration_ms,
        )

def test_empty_request_summary(monitoring_store):
    summary = monitoring_store.get_request_summary()

    assert summary["total_requests"] == 0
    assert summary["error_rate"] == 0.0
    assert summary["latency_ms"]["p95"] == 0.0


def test_request_summary(monitoring_store):
    monitoring_store.record_request("GET", "/health", 200, 10.0)
    monitoring_store.record_request("GET", "/health", 200, 20.0)
    monitoring_store.record_request("GET", "/health", 404, 30.0)
    monitoring_store.record_request("POST", "/feedback", 500, 40.0)

    today = datetime.now(timezone.utc).date().isoformat()

    summary = monitoring_store.get_request_summary()

    assert summary["total_requests"] == 4
    assert summary["successful_requests"] == 2
    assert summary["client_errors"] == 1
    assert summary["server_errors"] == 1
    assert summary["error_rate"] == 0.5
    assert summary["by_day"] == {today: 4}


    assert summary["latency_ms"] == {
        "average": 25.0,
        "median": 25.0,
        "p95": 40.0,
    }

    assert summary["by_endpoint"] == {
        "/health": 3,
        "/feedback": 1,
    }

    assert summary["by_method"] == {
        "GET": 3,
        "POST": 1,
    }

    assert summary["by_status_code"] == {
        "200": 2,
        "404": 1,
        "500": 1,
    }


def test_monitoring_report_combines_request_and_feedback_summaries(
    tmp_path,
):
    from bookloop.data.feedback import FeedbackStore
    from bookloop.data.monitoring import MonitoringStore

    monitoring_store = MonitoringStore(
        tmp_path / "monitoring.sqlite3"
    )
    feedback_store = FeedbackStore(
        tmp_path / "feedback.sqlite3"
    )

    monitoring_store.record_request(
        method="GET",
        endpoint="/health",
        status_code=200,
        duration_ms=12.5,
    )

    report = monitoring_store.get_monitoring_report(feedback_store)

    assert report["requests"]["total_requests"] == 1
    assert report["requests"]["successful_requests"] == 1
    assert report["feedback"]["total_feedback"] == 0
    assert report["feedback"]["by_day"] == {}

def test_monitoring_report(monitoring_store, tmp_path):
    from bookloop.data.feedback import FeedbackStore

    feedback_store = FeedbackStore(tmp_path / "feedback.sqlite3")

    monitoring_store.record_request("GET", "/health", 200, 12.5)

    report = monitoring_store.get_monitoring_report(feedback_store)

    assert report["requests"]["total_requests"] == 1
    assert report["requests"]["successful_requests"] == 1
    assert report["feedback"]["total_feedback"] == 0
    assert report["feedback"]["by_day"] == {}


def test_monitoring_report_includes_feedback(
    monitoring_store,
    tmp_path,
):
    from bookloop.data.feedback import FeedbackStore

    feedback_store = FeedbackStore(tmp_path / "feedback.sqlite3")

    batch = feedback_store.create_recommendation_batch(
        book_ids=["book-1"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    feedback_store.add_feedback(
        recommendation_id=batch['recommendation_id'],
        book_id="book-1",
        feedback_type="like",
        rating=5,
        source="hybrid",
        model_version="hybrid-v1",
    )

    report = monitoring_store.get_monitoring_report(feedback_store)

    assert report["feedback"]["total_feedback"] == 1
    assert report["feedback"]["by_type"] == {"like": 1}
    assert report["requests"]["total_requests"] == 0

def test_detect_behavior_changes_finds_significant_changes(
    monitoring_store,
    monkeypatch,
):
    reference_date = datetime(2026, 12, 29).date()
    baseline_day = (reference_date - timedelta(days=13)).isoformat()
    current_day = (reference_date - timedelta(days=6)).isoformat()

    request_summary = {
        "daily_metrics": {
            baseline_day: {
                "total_requests": 20,
                "errors": 0,
                "average_latency_ms": 100.0,
            },
            current_day: {
                "total_requests": 40,
                "errors": 4,
                "average_latency_ms": 200.0,
            },
        }
    }

    feedback_summary = {
        "by_day": {
            baseline_day: 10,
            current_day: 20,
        },
        "by_day_type": {
            baseline_day: {"like": 10},
            current_day: {"dislike": 20},
        },
    }

    feedback_store = SimpleNamespace(
        get_feedback_summary=lambda: feedback_summary
    )

    monkeypatch.setattr(
        monitoring_store,
        "get_request_summary",
        lambda: request_summary,
    )

    report = monitoring_store.detect_behavior_changes(
        feedback_store,
        reference_date=reference_date,
    )

    detected_metrics = {
        change["metric"] for change in report["changes"]
    }

    assert report["changes_detected"] == len(report["changes"])
    assert {
        "request_volume",
        "feedback_volume",
        "error_rate",
        "average_latency_ms",
        "feedback_type:like",
        "feedback_type:dislike",
    }.issubset(detected_metrics)


def test_detect_behavior_changes_ignores_insufficient_data(
    monitoring_store,
    monkeypatch,
):
    reference_date = datetime(2026, 12, 29).date()
    baseline_day = (reference_date - timedelta(days=13)).isoformat()
    current_day = (reference_date - timedelta(days=6)).isoformat()

    request_summary = {
        "daily_metrics": {
            baseline_day: {
                "total_requests": 9,
                "errors": 0,
                "average_latency_ms": 100.0,
            },
            current_day: {
                "total_requests": 100,
                "errors": 50,
                "average_latency_ms": 500.0,
            },
        }
    }

    feedback_summary = {
        "by_day": {
            baseline_day: 4,
            current_day: 20,
        },
        "by_day_type": {
            baseline_day: {"like": 4},
            current_day: {"dislike": 20},
        },
    }

    feedback_store = SimpleNamespace(
        get_feedback_summary=lambda: feedback_summary
    )

    monkeypatch.setattr(
        monitoring_store,
        "get_request_summary",
        lambda: request_summary,
    )

    report = monitoring_store.detect_behavior_changes(
        feedback_store,
        reference_date=reference_date,
    )

    assert report["changes_detected"] == 0
    assert report["changes"] == []


def test_detect_behavior_changes_handles_empty_data(
    monitoring_store,
    monkeypatch,
):
    feedback_store = SimpleNamespace(
        get_feedback_summary=lambda: {
            "by_day": {},
            "by_day_type": {},
        }
    )

    monkeypatch.setattr(
        monitoring_store,
        "get_request_summary",
        lambda: {"daily_metrics": {}},
    )

    report = monitoring_store.detect_behavior_changes(
        feedback_store,
        reference_date=datetime(2026, 12, 29).date(),
    )

    assert report["changes_detected"] == 0
    assert report["changes"] == []
    assert report["current"]["requests"]["requests"] == 0
    assert report["current"]["feedback"]["total_feedback"] == 0