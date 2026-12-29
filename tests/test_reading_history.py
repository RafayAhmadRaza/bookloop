
import pytest

from bookloop.data.reading_history import ReadingHistoryStore


@pytest.fixture
def store(tmp_path):
    return ReadingHistoryStore(
        tmp_path / "reading_history.sqlite3"
    )


def test_add_reading_history_entry(store):
    entry = store.add_or_update(
        user_id=1,
        book_id="book-1",
        status="read",
    )

    assert entry["user_id"] == "1"
    assert entry["book_id"] == "book-1"
    assert entry["status"] == "read"
    assert entry["finished_at"] is not None


def test_add_currently_reading_entry(store):
    entry = store.add_or_update(
        user_id=1,
        book_id="book-1",
        status="currently_reading",
        started_at="2026-12-01",
    )

    assert entry["status"] == "currently_reading"
    assert entry["started_at"] == "2026-12-01"
    assert entry["finished_at"] is None


def test_update_existing_entry(store):
    original = store.add_or_update(
        user_id=1,
        book_id="book-1",
        status="currently_reading",
    )

    updated = store.add_or_update(
        user_id=1,
        book_id="book-1",
        status="read",
    )

    assert updated["status"] == "read"
    assert updated["created_at"] == original["created_at"]
    assert updated["updated_at"] >= original["updated_at"]
    assert len(store.get_history(1)) == 1


def test_history_isolated_between_users(store):
    store.add_or_update(1, "book-1", "read")
    store.add_or_update(2, "book-2", "read")

    assert len(store.get_history(1)) == 1
    assert store.get_history(1)[0]["book_id"] == "book-1"


def test_get_history_filters_by_status(store):
    store.add_or_update(1, "book-1", "read")
    store.add_or_update(1, "book-2", "currently_reading")

    assert len(store.get_history(1, status="read")) == 1
    assert len(
        store.get_history(1, status="currently_reading")
    ) == 1


def test_get_read_book_ids(store):
    store.add_or_update(1, "book-1", "read")
    store.add_or_update(1, "book-2", "currently_reading")

    assert store.get_read_book_ids(1) == {"book-1"}


def test_delete_entry(store):
    store.add_or_update(1, "book-1", "read")

    assert store.delete_entry(1, "book-1") is True
    assert store.delete_entry(1, "book-1") is False
    assert store.get_history(1) == []


@pytest.mark.parametrize(
    "user_id,book_id,status",
    [
        (1, "", "read"),
        (1, "book-1", "invalid"),
        ("", "book-1", "read"),
    ],
)
def test_add_or_update_rejects_invalid_values(
    store,
    user_id,
    book_id,
    status,
):
    with pytest.raises(ValueError):
        store.add_or_update(user_id, book_id, status)


def test_get_history_rejects_invalid_status(store):
    with pytest.raises(ValueError):
        store.get_history(1, status="invalid")

def test_get_excluded_book_ids(store):
    store.add_or_update(1, "book-1", "read")
    store.add_or_update(1, "book-2", "currently_reading")

    assert store.get_excluded_book_ids(1) == {
        "book-1",
        "book-2",
    }