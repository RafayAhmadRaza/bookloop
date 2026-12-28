
import pytest
import sqlite3
from bookloop.data.feedback import FeedbackStore

@pytest.fixture
def store(tmp_path):
    return FeedbackStore(tmp_path / "feedback.sqlite3")


def test_add_feedback_persists_event(store):
    batch = store.create_recommendation_batch(
        book_ids=["123"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    event = store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="123",
        feedback_type="like",
        source="hybrid",
        model_version="hybrid-v1",
        rating=5,
        session_id="session-001",
    )

    with sqlite3.connect(store.db_path) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM feedback_events
            WHERE event_id = ?
            """,
            (event["event_id"],),
        ).fetchone()

    assert row is not None
    assert row[1] == batch["recommendation_id"]
    assert row[2] == "123"
    assert row[3] == "like"
    assert row[4] == 5
    assert row[5] == "hybrid"

def test_feedback_survives_store_reinitialization(tmp_path):
    db_path = tmp_path / "feedback.sqlite3"

    first_store = FeedbackStore(db_path)

    batch = first_store.create_recommendation_batch(
        book_ids=["456"],
        source="cold_start",
        model_version="content-v1",
    )

    event = first_store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="456",
        feedback_type="read",
        source="cold_start",
        model_version="content-v1",
    )

    second_store = FeedbackStore(db_path)

    with sqlite3.connect(second_store.db_path) as connection:
        row = connection.execute(
            """
            SELECT event_id, feedback_type, rating
            FROM feedback_events
            WHERE event_id = ?
            """,
            (event["event_id"],),
        ).fetchone()

    assert row == (event["event_id"], "read", None)

@pytest.mark.parametrize(
    "feedback_type",
    ["unknown", "", "READ"],
)
def test_rejects_invalid_feedback_type(store, feedback_type):
    with pytest.raises(ValueError, match="feedback type"):
        store.add_feedback(
            recommendation_id="batch-001",
            book_id="123",
            feedback_type=feedback_type,
            source="hybrid",
            model_version="hybrid-v1",
        )


@pytest.mark.parametrize("rating", [0, 6, -1, 4.5, True])
def test_rejects_invalid_rating(store, rating):
    with pytest.raises(ValueError, match="Rating"):
        store.add_feedback(
            recommendation_id="batch-001",
            book_id="123",
            feedback_type="like",
            source="hybrid",
            model_version="hybrid-v1",
            rating=rating,
        )


def test_rejects_invalid_source(store):
    with pytest.raises(ValueError, match="feedback source"):
        store.add_feedback(
            recommendation_id="batch-001",
            book_id="123",
            feedback_type="like",
            source="storygraph",
            model_version="hybrid-v1",
        )


def test_rejects_empty_required_fields(store):
    with pytest.raises(ValueError, match="cannot be empty"):
        store.add_feedback(
            recommendation_id="",
            book_id="123",
            feedback_type="like",
            source="hybrid",
            model_version="hybrid-v1",
        )



def test_create_recommendation_batch(store):
    batch = store.create_recommendation_batch(
        book_ids=["123", "456", "789"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    assert batch["recommendation_id"]
    assert batch["book_ids"] == ["123", "456", "789"]

    assert store.was_recommended(
        batch["recommendation_id"],
        "123",
    )

    assert not store.was_recommended(
        batch["recommendation_id"],
        "999",
    )


def test_rejects_empty_recommendation_batch(store):
    with pytest.raises(ValueError, match="At least one"):
        store.create_recommendation_batch(
            book_ids=[],
            source="hybrid",
            model_version="hybrid-v1",
        )


def test_rejects_duplicate_batch_books(store):
    with pytest.raises(ValueError, match="Duplicate"):
        store.create_recommendation_batch(
            book_ids=["123", "123"],
            source="hybrid",
            model_version="hybrid-v1",
        )


def test_feedback_requires_existing_batch(store):
    with pytest.raises(ValueError, match="Unknown recommendation"):
        store.add_feedback(
            recommendation_id="nonexistent",
            book_id="123",
            feedback_type="like",
            source="hybrid",
            model_version="hybrid-v1",
        )


def test_feedback_requires_recommended_book(store):
    batch = store.create_recommendation_batch(
        book_ids=["123"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    with pytest.raises(ValueError, match="not part"):
        store.add_feedback(
            recommendation_id=batch["recommendation_id"],
            book_id="456",
            feedback_type="like",
            source="hybrid",
            model_version="hybrid-v1",
        )


def test_feedback_requires_matching_batch_metadata(store):
    batch = store.create_recommendation_batch(
        book_ids=["123"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    with pytest.raises(ValueError, match="does not match"):
        store.add_feedback(
            recommendation_id=batch["recommendation_id"],
            book_id="123",
            feedback_type="like",
            source="cold_start",
            model_version="hybrid-v1",
        )

