import pandas as pd
import pytest

from bookloop.data.storygraph_store import (
    STORYGRAPH_COLUMNS,
    StoryGraphStore,
)


@pytest.fixture
def store(tmp_path):
    return StoryGraphStore(db_path=tmp_path / "storygraph.sqlite3")


@pytest.fixture
def sample_mapping():
    return pd.DataFrame(
        [
            {
                "storygraph_row": 0,
                "storygraph_title": "The Hobbit",
                "storygraph_author": "J.R.R. Tolkien",
                "storygraph_isbn": "9780547928227",
                "read_status": "read",
                "star_rating": 5.0,
                "match_status": "matched",
                "match_method": "isbn13",
                "goodbooks_book_id": "1",
                "goodbooks_title": "The Hobbit",
                "goodbooks_authors": "J.R.R. Tolkien",
                "candidate_ids": None,
            },
            {
                "storygraph_row": 1,
                "storygraph_title": "Private Book",
                "storygraph_author": "Private Author",
                "storygraph_isbn": None,
                "read_status": "to-read",
                "star_rating": None,
                "match_status": "unmatched",
                "match_method": None,
                "goodbooks_book_id": None,
                "goodbooks_title": None,
                "goodbooks_authors": None,
                "candidate_ids": None,
            },
            {
                "storygraph_row": 2,
                "storygraph_title": "Ambiguous Book",
                "storygraph_author": "Some Author",
                "storygraph_isbn": None,
                "read_status": "read",
                "star_rating": 3.0,
                "match_status": "ambiguous",
                "match_method": "title_author",
                "goodbooks_book_id": None,
                "goodbooks_title": None,
                "goodbooks_authors": None,
                "candidate_ids": "10;20",
            },
        ],
        columns=STORYGRAPH_COLUMNS,
    )


def test_replace_and_retrieve_preserves_all_mapping_rows(
    store,
    sample_mapping,
):
    count = store.replace_user_import("user-1", sample_mapping)

    result = store.get_user_mapping("user-1")

    assert count == 3
    assert len(result) == 3
    assert list(result.columns) == STORYGRAPH_COLUMNS
    assert result["match_status"].tolist() == [
        "matched",
        "unmatched",
        "ambiguous",
    ]
    assert result.loc[0, "goodbooks_book_id"] == "1"
    assert result.loc[1, "storygraph_title"] == "Private Book"
    assert result.loc[2, "candidate_ids"] == "10;20"


def test_users_can_store_rows_with_same_storygraph_row(
    store,
    sample_mapping,
):
    store.replace_user_import("user-1", sample_mapping)
    store.replace_user_import("user-2", sample_mapping)

    user_1 = store.get_user_mapping("user-1")
    user_2 = store.get_user_mapping("user-2")

    assert len(user_1) == 3
    assert len(user_2) == 3
    assert user_1.equals(user_2)


def test_replacement_only_affects_selected_user(
    store,
    sample_mapping,
):
    store.replace_user_import("user-1", sample_mapping)
    store.replace_user_import("user-2", sample_mapping)

    replacement = sample_mapping.iloc[[0]].copy()
    replacement["storygraph_title"] = "Replacement Book"

    count = store.replace_user_import("user-1", replacement)

    user_1 = store.get_user_mapping("user-1")
    user_2 = store.get_user_mapping("user-2")

    assert count == 1
    assert len(user_1) == 1
    assert user_1.iloc[0]["storygraph_title"] == "Replacement Book"
    assert len(user_2) == 3


def test_delete_only_removes_selected_users_import(
    store,
    sample_mapping,
):
    store.replace_user_import("user-1", sample_mapping)
    store.replace_user_import("user-2", sample_mapping)

    deleted = store.delete_user_import("user-1")

    assert deleted is True
    assert store.get_user_mapping("user-1").empty
    assert len(store.get_user_mapping("user-2")) == 3

    assert store.delete_user_import("user-1") is False


@pytest.mark.parametrize("user_id", ["", " ", None])
def test_rejects_empty_user_id(
    store,
    sample_mapping,
    user_id,
):
    with pytest.raises(ValueError, match="User ID"):
        store.replace_user_import(user_id, sample_mapping)


def test_rejects_empty_mapping(store):
    empty_mapping = pd.DataFrame(columns=STORYGRAPH_COLUMNS)

    with pytest.raises(ValueError, match="cannot be empty"):
        store.replace_user_import("user-1", empty_mapping)


def test_rejects_mapping_with_missing_columns(
    store,
    sample_mapping,
):
    incomplete = sample_mapping.drop(columns=["candidate_ids"])

    with pytest.raises(ValueError, match="missing columns"):
        store.replace_user_import("user-1", incomplete)


def test_failed_replacement_preserves_previous_import(
    store,
    sample_mapping,
):
    store.replace_user_import("user-1", sample_mapping)

    duplicate_rows = pd.concat(
        [sample_mapping.iloc[[0]], sample_mapping.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(Exception):
        store.replace_user_import("user-1", duplicate_rows)

    result = store.get_user_mapping("user-1")

    assert len(result) == 3
    assert result["storygraph_title"].tolist() == [
        "The Hobbit",
        "Private Book",
        "Ambiguous Book",
    ]
