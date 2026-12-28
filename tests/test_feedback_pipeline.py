
import mlflow
import pandas as pd
import pytest

from bookloop.data.feedback import FeedbackStore
from bookloop.pipelines.hybrid_training import prepare_feedback
from bookloop.pipelines.hybrid_training import evaluate_feedback_model
from bookloop.pipelines import hybrid_training

@pytest.fixture
def feedback_db(tmp_path):
    db_path = tmp_path / "feedback.sqlite3"
    store = FeedbackStore(db_path)
    return db_path, store


def test_prepare_feedback_empty_database(feedback_db, monkeypatch):
    db_path, _ = feedback_db
    logged_metrics = {}

    monkeypatch.setattr(
        mlflow,
        "log_metric",
        lambda name, value: logged_metrics.update({name: value}),
    )

    result = prepare_feedback.source_object(
        feedback_db_path=str(db_path),
    )

    assert isinstance(result, pd.DataFrame)
    assert result.empty
    assert logged_metrics == {
        "feedback_total": 0,
        "feedback_positive": 0,
        "feedback_negative": 0,
    }


def test_prepare_feedback_with_events(feedback_db, monkeypatch):
    db_path, store = feedback_db

    batch = store.create_recommendation_batch(
        book_ids=["123", "456", "789"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    for book_id, feedback_type in [
        ("123", "like"),
        ("456", "dislike"),
        ("789", "read"),
    ]:
        store.add_feedback(
            recommendation_id=batch["recommendation_id"],
            book_id=book_id,
            feedback_type=feedback_type,
            source="hybrid",
            model_version="hybrid-v1",
        )

    logged_metrics = {}

    monkeypatch.setattr(
        mlflow,
        "log_metric",
        lambda name, value: logged_metrics.update({name: value}),
    )

    result = prepare_feedback.source_object(
        feedback_db_path=str(db_path),
    )

    assert len(result) == 2
    assert set(result["feedback_type"]) == {"like", "dislike"}

    assert logged_metrics == {
        "feedback_total": 2,
        "feedback_positive": 1,
        "feedback_negative": 1,
    }


def test_evaluate_feedback_model_empty_database(
    feedback_db,
    monkeypatch,
):
    db_path, _ = feedback_db
    logged_metrics = {}

    monkeypatch.setattr(
        mlflow,
        "log_metric",
        lambda name, value: logged_metrics.update({name: value}),
    )

    result = evaluate_feedback_model.source_object(
        feedback_db_path=str(db_path),
        book_ids=["101", "102"],
    )

    assert result["overall"]["total_events"] == 0
    assert result["overall"]["preference_events"] == 0
    assert result["overall"]["read_events"] == 0
    assert result["by_model"].empty

    assert logged_metrics["feedback_eval_positive_rate"] == 0.0
    assert logged_metrics["feedback_eval_negative_rate"] == 0.0


def test_evaluate_feedback_model_with_events(
    feedback_db,
    monkeypatch,
):
    db_path, store = feedback_db

    batch = store.create_recommendation_batch(
        book_ids=["101", "102", "103"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    for book_id, feedback_type in [
        ("101", "like"),
        ("102", "dislike"),
        ("103", "read"),
    ]:
        store.add_feedback(
            recommendation_id=batch["recommendation_id"],
            book_id=book_id,
            feedback_type=feedback_type,
            source="hybrid",
            model_version="hybrid-v1",
        )

    logged_metrics = {}

    monkeypatch.setattr(
        mlflow,
        "log_metric",
        lambda name, value: logged_metrics.update({name: value}),
    )

    result = evaluate_feedback_model.source_object(
        feedback_db_path=str(db_path),
        book_ids=["101", "102"],
    )

    overall = result["overall"]

    assert overall["total_events"] == 3
    assert overall["preference_events"] == 2
    assert overall["read_events"] == 1
    assert overall["positive_events"] == 1
    assert overall["negative_events"] == 1
    assert overall["catalogue_coverage"] == 1.0

    assert logged_metrics["feedback_eval_positive_rate"] == 0.5
    assert logged_metrics["feedback_eval_negative_rate"] == 0.5
    assert logged_metrics[
        "feedback_eval_hybrid_hybrid-v1_preference_events"
    ] == 2.0


def test_check_feedback_eligibility_with_empty_database(monkeypatch):
    class FakeFeedbackStore:
        def __init__(self, db_path):
            pass

        def get_feedback_events(self):
            return []

        def get_processed_feedback_event_ids(self):
            return set()

    metrics = []

    monkeypatch.setattr(
        hybrid_training,
        "FeedbackStore",
        FakeFeedbackStore,
    )
    monkeypatch.setattr(
        hybrid_training.mlflow,
        "log_metric",
        lambda name, value: metrics.append((name, value)),
    )

    result = hybrid_training.check_feedback_eligibility.source_object(
        feedback_db_path="test.sqlite3",
    )

    assert result["eligible"] is False
    assert result["total_feedback"] == 0
    assert result["positive_feedback"] == 0
    assert result["negative_feedback"] == 0
    assert result["processed_events_excluded"] == 0

    assert ("feedback_eligibility", 0) in metrics


def test_check_feedback_eligibility_with_sufficient_feedback(monkeypatch):
    events = [
        {
            "event_id": f"event-{i}",
            "feedback_type": "like" if i < 2 else "dislike",
        }
        for i in range(3)
    ]

    class FakeFeedbackStore:
        def __init__(self, db_path):
            pass

        def get_feedback_events(self):
            return events

        def get_processed_feedback_event_ids(self):
            return set()

    monkeypatch.setattr(
        hybrid_training,
        "FeedbackStore",
        FakeFeedbackStore,
    )
    monkeypatch.setattr(
        hybrid_training.mlflow,
        "log_metric",
        lambda *args: None,
    )

    result = hybrid_training.check_feedback_eligibility.source_object(
        feedback_db_path="test.sqlite3",
        min_feedback=3,
        min_positive=2,
        min_negative=1,
    )

    assert result["eligible"] is True
    assert result["total_feedback"] == 3
    assert result["positive_feedback"] == 2
    assert result["negative_feedback"] == 1


def test_check_feedback_eligibility_excludes_processed_events(monkeypatch):
    events = [
        {"event_id": "event-1", "feedback_type": "like"},
        {"event_id": "event-2", "feedback_type": "like"},
        {"event_id": "event-3", "feedback_type": "dislike"},
    ]

    class FakeFeedbackStore:
        def __init__(self, db_path):
            pass

        def get_feedback_events(self):
            return events

        def get_processed_feedback_event_ids(self):
            return {"event-1"}

    monkeypatch.setattr(
        hybrid_training,
        "FeedbackStore",
        FakeFeedbackStore,
    )
    monkeypatch.setattr(
        hybrid_training.mlflow,
        "log_metric",
        lambda *args: None,
    )

    result = hybrid_training.check_feedback_eligibility.source_object(
        feedback_db_path="test.sqlite3",
        min_feedback=3,
        min_positive=1,
        min_negative=1,
    )

    assert result["eligible"] is False
    assert result["total_feedback"] == 2
    assert result["positive_feedback"] == 1
    assert result["negative_feedback"] == 1
    assert result["processed_events_excluded"] == 1
