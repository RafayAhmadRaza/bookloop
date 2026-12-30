import pytest

from bookloop.training.feedback_eligibility import (
    assess_feedback_eligibility,
)


@pytest.fixture
def feedback_events():
    events = []

    for i in range(30):
        events.append(
            {
                "event_id": f"like-{i}",
                "feedback_type": "like",
            }
        )

    for i in range(25):
        events.append(
            {
                "event_id": f"dislike-{i}",
                "feedback_type": "dislike",
            }
        )

    for i in range(10):
        events.append(
            {
                "event_id": f"not-interested-{i}",
                "feedback_type": "not_interested",
            }
        )

    for i in range(20):
        events.append(
            {
                "event_id": f"read-{i}",
                "feedback_type": "read",
            }
        )

    return events


def test_feedback_is_eligible_when_thresholds_are_met(feedback_events):
    result = assess_feedback_eligibility(
        feedback_events,
        min_feedback=50,
        min_positive=30,
        min_negative=30,
    )

    assert result["eligible"] is True
    assert result["total_feedback"] == 65
    assert result["positive_feedback"] == 30
    assert result["negative_feedback"] == 35
    assert result["reasons"] == []


def test_read_events_do_not_count_toward_eligibility(feedback_events):
    result = assess_feedback_eligibility(
        feedback_events,
        min_feedback=66,
        min_positive=30,
        min_negative=30,
    )

    assert result["eligible"] is False
    assert result["total_feedback"] == 65
    assert result["reasons"] == ["Insufficient new feedback events."]


def test_processed_events_are_excluded(feedback_events):
    processed = {f"like-{i}" for i in range(20)}

    result = assess_feedback_eligibility(
        feedback_events,
        processed_event_ids=processed,
        min_feedback=40,
        min_positive=20,
        min_negative=20,
    )

    assert result["eligible"] is False
    assert result["total_feedback"] == 45
    assert result["positive_feedback"] == 10
    assert result["negative_feedback"] == 35
    assert result["processed_events_excluded"] == 20


def test_insufficient_positive_feedback(feedback_events):
    result = assess_feedback_eligibility(
        feedback_events,
        min_feedback=30,
        min_positive=31,
        min_negative=20,
    )

    assert result["eligible"] is False
    assert "Insufficient positive feedback." in result["reasons"]


def test_insufficient_negative_feedback(feedback_events):
    result = assess_feedback_eligibility(
        feedback_events,
        min_feedback=30,
        min_positive=20,
        min_negative=36,
    )

    assert result["eligible"] is False
    assert "Insufficient negative feedback." in result["reasons"]


def test_empty_feedback_is_not_eligible():
    result = assess_feedback_eligibility([])

    assert result["eligible"] is False
    assert result["total_feedback"] == 0
    assert result["positive_feedback"] == 0
    assert result["negative_feedback"] == 0
    assert len(result["reasons"]) == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_feedback": 0},
        {"min_feedback": -1},
        {"min_positive": -1},
        {"min_negative": -1},
    ],
)
def test_invalid_thresholds_are_rejected(kwargs):
    with pytest.raises(ValueError, match="Invalid feedback eligibility thresholds"):
        assess_feedback_eligibility([], **kwargs)
