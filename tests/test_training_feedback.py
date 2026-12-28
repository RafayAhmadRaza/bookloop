import pandas as pd

from bookloop.training.feedback import prepare_feedback_dataset
from bookloop.data.feedback import FeedbackStore
from bookloop.training.feedback import load_feedback_dataset
from bookloop.training.feedback import validate_feedback_dataset
import pytest




def test_prepare_feedback_dataset_maps_preferences():
    events = [
        {
            "book_id": "123",
            "feedback_type": "like",
            "rating": 5,
            "source": "hybrid",
            "model_version": "hybrid-v1",
            "created_at": "2026-12-28T10:00:00+00:00",
        },
        {
            "book_id": "456",
            "feedback_type": "dislike",
            "rating": 1,
            "source": "hybrid",
            "model_version": "hybrid-v1",
            "created_at": "2026-12-28T10:01:00+00:00",
        },
        {
            "book_id": "789",
            "feedback_type": "not_interested",
            "rating": None,
            "source": "cold_start",
            "model_version": "goodbooks-v2-v1",
            "created_at": "2026-12-28T10:02:00+00:00",
        },
    ]

    result = prepare_feedback_dataset(events)

    assert result["preference"].tolist() == [1, -1, -1]
    assert result["book_id"].tolist() == ["123", "456", "789"]


def test_read_events_are_excluded():
    events = [
        {
            "book_id": "123",
            "feedback_type": "read",
            "rating": 5,
            "source": "hybrid",
            "model_version": "hybrid-v1",
            "created_at": "2026-12-28T10:00:00+00:00",
        }
    ]

    result = prepare_feedback_dataset(events)

    assert result.empty


def test_empty_feedback_returns_empty_dataset():
    result = prepare_feedback_dataset([])

    assert isinstance(result, pd.DataFrame)
    assert result.empty
    assert "preference" in result.columns


def test_load_feedback_dataset_from_store(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")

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

    result = load_feedback_dataset(store)

    assert result["book_id"].tolist() == ["123", "456"]
    assert result["preference"].tolist() == [1, -1]


def test_load_feedback_dataset_from_empty_store(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")

    result = load_feedback_dataset(store)

    assert result.empty
    assert "preference" in result.columns



def valid_feedback_frame():
    return pd.DataFrame([
        {
            "book_id": "123",
            "feedback_type": "like",
            "rating": 5,
            "preference": 1,
            "source": "hybrid",
            "model_version": "hybrid-v1",
            "created_at": "2026-12-28T10:00:00+00:00",
        }
    ])


def test_validate_feedback_dataset_accepts_valid_data():
    feedback = valid_feedback_frame()

    result = validate_feedback_dataset(feedback)

    assert len(result) == 1
    assert result["preference"].tolist() == [1]


@pytest.mark.parametrize(
    "invalid_book_id",
    [None, ""],
)
def test_validate_feedback_dataset_rejects_invalid_book_ids(
    invalid_book_id,
):
    feedback = valid_feedback_frame()
    feedback.loc[0, "book_id"] = invalid_book_id

    with pytest.raises(ValueError, match="book IDs"):
        validate_feedback_dataset(feedback)


@pytest.mark.parametrize("preference", [0, 2, -2, None])
def test_validate_feedback_dataset_rejects_invalid_preferences(
    preference,
):
    feedback = valid_feedback_frame()
    feedback.loc[0, "preference"] = preference

    with pytest.raises(ValueError, match="Preference labels"):
        validate_feedback_dataset(feedback)


def test_validate_feedback_dataset_rejects_unsupported_types():
    feedback = valid_feedback_frame()
    feedback.loc[0, "feedback_type"] = "read"

    with pytest.raises(ValueError, match="unsupported feedback types"):
        validate_feedback_dataset(feedback)


def test_validate_feedback_dataset_rejects_invalid_sources():
    feedback = valid_feedback_frame()
    feedback.loc[0, "source"] = "storygraph"

    with pytest.raises(ValueError, match="invalid sources"):
        validate_feedback_dataset(feedback)


def test_validate_feedback_dataset_preserves_duplicate_events():
    feedback = pd.concat(
        [valid_feedback_frame(), valid_feedback_frame()],
        ignore_index=True,
    )

    result = validate_feedback_dataset(feedback)

    assert len(result) == 2
    assert result["book_id"].tolist() == ["123", "123"]





from bookloop.training.feedback import (
    prepare_feedback_training_dataset,
)


def test_prepare_feedback_training_dataset_preserves_event_ids():
    events = [
        {
            "event_id": "event-1",
            "book_id": "book-1",
            "feedback_type": "like",
            "rating": None,
            "source": "hybrid",
            "model_version": "hybrid-v1",
            "created_at": "2026-12-28T10:00:00+00:00",
        },
        {
            "event_id": "event-2",
            "book_id": "book-2",
            "feedback_type": "dislike",
            "rating": None,
            "source": "cold_start",
            "model_version": "goodbooks-v2-v1",
            "created_at": "2026-12-28T10:01:00+00:00",
        },
    ]

    result = prepare_feedback_training_dataset(events)

    assert result["event_id"].tolist() == ["event-1", "event-2"]
    assert result["preference"].tolist() == [1, -1]


def test_prepare_feedback_training_dataset_excludes_reads():
    events = [
        {
            "event_id": "event-1",
            "book_id": "book-1",
            "feedback_type": "read",
            "rating": None,
            "source": "hybrid",
            "model_version": "hybrid-v1",
            "created_at": "2026-12-28T10:00:00+00:00",
        },
    ]

    result = prepare_feedback_training_dataset(events)

    assert result.empty
    assert "event_id" in result.columns


def test_prepare_feedback_training_dataset_handles_empty_input():
    result = prepare_feedback_training_dataset([])

    assert result.empty
    assert "event_id" in result.columns


def test_prepare_feedback_training_dataset_rejects_duplicate_event_ids():
    events = [
        {
            "event_id": "event-1",
            "book_id": "book-1",
            "feedback_type": "like",
            "rating": None,
            "source": "hybrid",
            "model_version": "hybrid-v1",
            "created_at": "2026-12-28T10:00:00+00:00",
        },
        {
            "event_id": "event-1",
            "book_id": "book-2",
            "feedback_type": "dislike",
            "rating": None,
            "source": "hybrid",
            "model_version": "hybrid-v1",
            "created_at": "2026-12-28T10:01:00+00:00",
        },
    ]

    import pytest

    with pytest.raises(ValueError, match="non-empty and unique"):
        prepare_feedback_training_dataset(events)
