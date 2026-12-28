
import pandas as pd
import pytest

from bookloop.training.feedback_evaluation import evaluate_feedback


@pytest.fixture
def feedback_events():
    return [
        {
            "book_id": "101",
            "feedback_type": "like",
            "source": "hybrid",
            "model_version": "hybrid-v1",
        },
        {
            "book_id": "102",
            "feedback_type": "dislike",
            "source": "hybrid",
            "model_version": "hybrid-v1",
        },
        {
            "book_id": "999",
            "feedback_type": "not_interested",
            "source": "hybrid",
            "model_version": "hybrid-v1",
        },
        {
            "book_id": "103",
            "feedback_type": "read",
            "source": "hybrid",
            "model_version": "hybrid-v1",
        },
        {
            "book_id": "104",
            "feedback_type": "like",
            "source": "cold_start",
            "model_version": "goodbooks-v2-v1",
        },
    ]


def test_evaluate_feedback_overall_metrics(feedback_events):
    result = evaluate_feedback(
        feedback_events,
        book_ids=["101", "102", "103", "104"],
    )

    overall = result["overall"]

    assert overall["total_events"] == 5
    assert overall["preference_events"] == 4
    assert overall["read_events"] == 1

    assert overall["positive_events"] == 2
    assert overall["negative_events"] == 2

    assert overall["matched_preference_events"] == 3
    assert overall["unmatched_preference_events"] == 1

    assert overall["positive_rate"] == 0.5
    assert overall["negative_rate"] == 0.5
    assert overall["catalogue_coverage"] == 0.75


def test_evaluate_feedback_by_model(feedback_events):
    result = evaluate_feedback(
        feedback_events,
        book_ids=["101", "102", "103", "104"],
    )

    breakdown = result["by_model"]

    assert isinstance(breakdown, pd.DataFrame)
    assert len(breakdown) == 2

    hybrid = breakdown[
        breakdown["source"] == "hybrid"
    ].iloc[0]

    assert hybrid["model_version"] == "hybrid-v1"
    assert hybrid["total_events"] == 4
    assert hybrid["preference_events"] == 3
    assert hybrid["read_events"] == 1
    assert hybrid["positive_events"] == 1
    assert hybrid["negative_events"] == 2

    cold_start = breakdown[
        breakdown["source"] == "cold_start"
    ].iloc[0]

    assert cold_start["model_version"] == "goodbooks-v2-v1"
    assert cold_start["positive_events"] == 1
    assert cold_start["negative_events"] == 0


def test_read_events_are_not_positive_feedback():
    events = [
        {
            "book_id": "101",
            "feedback_type": "read",
            "source": "hybrid",
            "model_version": "hybrid-v1",
        }
    ]

    result = evaluate_feedback(events, book_ids=["101"])

    overall = result["overall"]

    assert overall["read_events"] == 1
    assert overall["preference_events"] == 0
    assert overall["positive_events"] == 0
    assert overall["negative_events"] == 0
    assert overall["positive_rate"] == 0.0
    assert overall["catalogue_coverage"] == 0.0


def test_evaluate_feedback_empty_events():
    result = evaluate_feedback([], book_ids=["101", "102"])

    assert result["overall"]["total_events"] == 0
    assert result["overall"]["preference_events"] == 0
    assert result["overall"]["read_events"] == 0
    assert result["overall"]["positive_rate"] == 0.0
    assert result["overall"]["negative_rate"] == 0.0
    assert result["overall"]["catalogue_coverage"] == 0.0

    assert result["by_model"].empty


def test_evaluate_feedback_rejects_unknown_feedback_type():
    events = [
        {
            "book_id": "101",
            "feedback_type": "maybe",
            "source": "hybrid",
            "model_version": "hybrid-v1",
        }
    ]

    with pytest.raises(ValueError, match="unsupported feedback types"):
        evaluate_feedback(events, book_ids=["101"])
