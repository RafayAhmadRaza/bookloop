import sqlite3

import pytest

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
            source="invalid",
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


def test_get_feedback_events_returns_empty_list(store):
    assert store.get_feedback_events() == []


def test_get_feedback_events_returns_saved_event(store):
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

    events = store.get_feedback_events()

    assert len(events) == 1
    assert events[0] == event


def test_get_feedback_events_returns_chronological_order(store):
    batch = store.create_recommendation_batch(
        book_ids=["123", "456"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    first_event = store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="123",
        feedback_type="like",
        source="hybrid",
        model_version="hybrid-v1",
    )

    second_event = store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="456",
        feedback_type="dislike",
        source="hybrid",
        model_version="hybrid-v1",
    )

    events = store.get_feedback_events()

    assert [event["event_id"] for event in events] == [
        first_event["event_id"],
        second_event["event_id"],
    ]


def test_processed_feedback_event_ids_initially_empty(store):
    assert store.get_processed_feedback_event_ids() == set()


def test_mark_feedback_events_processed_persists_ids(store):
    batch = store.create_recommendation_batch(
        book_ids=["book-1", "book-2"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    first = store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="book-1",
        feedback_type="like",
        source="hybrid",
        model_version="hybrid-v1",
    )
    second = store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="book-2",
        feedback_type="dislike",
        source="hybrid",
        model_version="hybrid-v1",
    )

    inserted = store.mark_feedback_events_processed(
        [first["event_id"], second["event_id"]],
        training_run_id="run-1",
    )

    assert inserted == 2
    assert store.get_processed_feedback_event_ids() == {
        first["event_id"],
        second["event_id"],
    }


def test_marking_processed_events_twice_does_not_overwrite_run(store):
    batch = store.create_recommendation_batch(
        book_ids=["book-1"],
        source="hybrid",
        model_version="hybrid-v1",
    )
    event = store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="book-1",
        feedback_type="like",
        source="hybrid",
        model_version="hybrid-v1",
    )

    event_id = event["event_id"]

    assert (
        store.mark_feedback_events_processed(
            [event_id],
            training_run_id="run-1",
        )
        == 1
    )

    assert (
        store.mark_feedback_events_processed(
            [event_id],
            training_run_id="run-2",
        )
        == 0
    )

    with store._connect() as connection:
        row = connection.execute(
            """
            SELECT training_run_id
            FROM processed_feedback_events
            WHERE event_id = ?
            """,
            (event_id,),
        ).fetchone()

    assert row["training_run_id"] == "run-1"


def test_mark_feedback_events_processed_rejects_unknown_event(store):
    with pytest.raises(ValueError, match="Unknown feedback event ID"):
        store.mark_feedback_events_processed(
            ["unknown-event"],
            training_run_id="run-1",
        )


def test_mark_feedback_events_processed_rejects_empty_run_id(store):
    with pytest.raises(ValueError, match="Training run ID cannot be empty"):
        store.mark_feedback_events_processed(
            [],
            training_run_id=" ",
        )


@pytest.mark.parametrize(
    "event_ids",
    [
        "not-a-list",
        ["event-1", ""],
        ["event-1", "event-1"],
    ],
)
def test_mark_feedback_events_processed_rejects_invalid_event_ids(store, event_ids):
    with pytest.raises(ValueError):
        store.mark_feedback_events_processed(
            event_ids,
            training_run_id="run-1",
        )


def test_mark_feedback_events_processed_accepts_empty_list(store):
    assert (
        store.mark_feedback_events_processed(
            [],
            training_run_id="run-1",
        )
        == 0
    )


def test_mark_feedback_events_processed_is_atomic(store):
    batch = store.create_recommendation_batch(
        book_ids=["book-1"],
        source="hybrid",
        model_version="hybrid-v1",
    )
    event = store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="book-1",
        feedback_type="like",
        source="hybrid",
        model_version="hybrid-v1",
    )

    with pytest.raises(ValueError, match="Unknown feedback event ID"):
        store.mark_feedback_events_processed(
            [event["event_id"], "unknown-event"],
            training_run_id="run-1",
        )

    assert store.get_processed_feedback_event_ids() == set()


def test_feedback_summary_empty(store):
    summary = store.get_feedback_summary()

    assert summary == {
        "total_feedback": 0,
        "by_type": {},
        "by_source": {},
        "by_model_version": {},
        "average_rating": None,
        "by_day": {},
        "by_day_type": {},
    }


def test_feedback_summary(store):
    batch = store.create_recommendation_batch(
        book_ids=["1", "2", "3"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="1",
        feedback_type="like",
        source="hybrid",
        model_version="hybrid-v1",
        rating=5,
    )

    store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="2",
        feedback_type="dislike",
        source="hybrid",
        model_version="hybrid-v1",
        rating=2,
    )

    store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="3",
        feedback_type="read",
        source="hybrid",
        model_version="hybrid-v1",
    )

    summary = store.get_feedback_summary()

    assert summary["total_feedback"] == 3
    assert summary["by_type"] == {
        "like": 1,
        "dislike": 1,
        "read": 1,
    }
    assert summary["by_source"] == {"hybrid": 3}
    assert summary["by_model_version"] == {"hybrid-v1": 3}
    assert summary["average_rating"] == 3.5


def test_recommendation_batch_stores_user_id(store):
    batch = store.create_recommendation_batch(
        book_ids=["123"],
        source="hybrid",
        model_version="hybrid-v1",
        user_id=42,
    )

    with store._connect() as connection:
        row = connection.execute(
            """
            SELECT user_id
            FROM recommendation_batches
            WHERE recommendation_id = ?
            """,
            (batch["recommendation_id"],),
        ).fetchone()

    assert row["user_id"] == "42"


def test_recommendation_batch_allows_missing_user_id(store):
    batch = store.create_recommendation_batch(
        book_ids=["123"],
        source="hybrid",
        model_version="hybrid-v1",
    )

    assert batch["user_id"] is None


def test_existing_recommendation_batches_get_user_id_column(tmp_path):
    db_path = tmp_path / "legacy.sqlite3"

    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE recommendation_batches (
                recommendation_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO recommendation_batches
            VALUES ('legacy-batch', 'hybrid', 'hybrid-v1', '2026-01-01')
            """
        )

    store = FeedbackStore(db_path)

    with store._connect() as connection:
        row = connection.execute(
            """
            SELECT user_id
            FROM recommendation_batches
            WHERE recommendation_id = 'legacy-batch'
            """
        ).fetchone()

    assert row["user_id"] is None


def test_get_user_storygraph_feedback_events(store):
    batch = store.create_recommendation_batch(
        book_ids=["storygraph:42"],
        source="storygraph",
        model_version="storygraph-profile-v1",
        user_id="user-1",
    )

    store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="storygraph:42",
        feedback_type="like",
        source="storygraph",
        model_version="storygraph-profile-v1",
    )

    events = store.get_user_storygraph_feedback_events("user-1")

    assert len(events) == 1
    assert events[0]["book_id"] == "storygraph:42"
    assert events[0]["user_id"] == "user-1"
    assert events[0]["source"] == "storygraph"


def test_storygraph_feedback_is_isolated_between_users(store):
    batch = store.create_recommendation_batch(
        book_ids=["storygraph:42"],
        source="storygraph",
        model_version="storygraph-profile-v1",
        user_id="user-1",
    )

    store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="storygraph:42",
        feedback_type="like",
        source="storygraph",
        model_version="storygraph-profile-v1",
    )

    assert len(store.get_user_storygraph_feedback_events("user-1")) == 1

    assert store.get_user_storygraph_feedback_events("user-2") == []
