import pandas as pd
import pytest

from bookloop.data.storygraph import (
    find_related_catalogue_books,
    match_storygraph,
    normalize_isbn,
    normalize_title,
)


def test_isbn_normalization():
    expected = "9780306406157"

    assert normalize_isbn("0306406152") == expected
    assert normalize_isbn("9780306406157") == expected
    assert normalize_isbn("306406152") == expected
    assert normalize_isbn("9.780306406157e+12") == expected


def test_title_normalization():
    assert normalize_title("The Hobbit (Middle-earth, #1)") == "the hobbit"
    assert normalize_title("Alice's Adventures in Wonderland") == (
        "alice s adventures in wonderland"
    )


def test_storygraph_matching(tmp_path):
    storygraph = pd.DataFrame(
        [
            {
                "Title": "ISBN Book",
                "Authors": "Author One",
                "ISBN/UID": "9780306406157",
                "Read Status": "read",
                "Star Rating": 5.0,
            },
            {
                "Title": "Unique Title",
                "Authors": "Author Two",
                "ISBN/UID": None,
                "Read Status": "read",
                "Star Rating": 4.0,
            },
            {
                "Title": "The Hobbit",
                "Authors": "J.R.R. Tolkien",
                "ISBN/UID": None,
                "Read Status": "read",
                "Star Rating": 5.0,
            },
            {
                "Title": "Shared Title",
                "Authors": "Unknown Author",
                "ISBN/UID": None,
                "Read Status": "read",
                "Star Rating": 3.0,
            },
            {
                "Title": "Missing Book",
                "Authors": "Unknown",
                "ISBN/UID": None,
                "Read Status": "to-read",
                "Star Rating": None,
            },
        ]
    )

    goodbooks = pd.DataFrame(
        [
            {
                "book_id": 1,
                "title": "ISBN Book",
                "original_title": None,
                "authors": "Author One",
                "isbn": "0306406152",
                "isbn13": None,
            },
            {
                "book_id": 2,
                "title": "Unique Title",
                "original_title": None,
                "authors": "Author Two",
                "isbn": None,
                "isbn13": None,
            },
            {
                "book_id": 7,
                "title": "The Hobbit",
                "original_title": "The Hobbit or There and Back Again",
                "authors": "J.R.R. Tolkien",
                "isbn": None,
                "isbn13": None,
            },
            {
                "book_id": 8,
                "title": "Shared Title",
                "original_title": None,
                "authors": "Author Three",
                "isbn": None,
                "isbn13": None,
            },
            {
                "book_id": 9,
                "title": "Shared Title",
                "original_title": None,
                "authors": "Author Four",
                "isbn": None,
                "isbn13": None,
            },
        ]
    )

    sg_path = tmp_path / "storygraph.csv"
    gb_path = tmp_path / "goodbooks.csv"
    output_path = tmp_path / "artifacts" / "book_mapping.csv"

    storygraph.to_csv(sg_path, index=False)
    goodbooks.to_csv(gb_path, index=False)

    result = match_storygraph(sg_path, gb_path, output_path)

    assert len(result) == 5
    assert result["match_status"].tolist() == [
        "matched",
        "matched",
        "matched",
        "ambiguous",
        "unmatched",
    ]

    assert result.iloc[0]["goodbooks_book_id"] == 1
    assert result.iloc[0]["match_method"] == "isbn"

    assert result.iloc[1]["goodbooks_book_id"] == 2
    assert result.iloc[1]["match_method"] == "title"

    assert result.iloc[2]["goodbooks_book_id"] == 7
    assert result.iloc[2]["match_method"] == "manual_override"

    assert result.iloc[3]["candidate_ids"] == "8;9"
    assert pd.isna(result.iloc[4]["goodbooks_book_id"])

    assert output_path.exists()
    saved = pd.read_csv(output_path)
    assert len(saved) == 5


def test_storygraph_matching_from_dataframes():
    from bookloop.data.storygraph import match_storygraph_data

    storygraph = pd.DataFrame(
        [
            {
                "Title": "Unique Title",
                "Authors": "Author One",
                "ISBN/UID": None,
                "Read Status": "read",
                "Star Rating": 5.0,
            }
        ]
    )

    goodbooks = pd.DataFrame(
        [
            {
                "book_id": 1,
                "title": "Unique Title",
                "original_title": None,
                "authors": "Author One",
                "isbn": None,
                "isbn13": None,
            }
        ]
    )

    result = match_storygraph_data(storygraph, goodbooks)

    assert len(result) == 1
    assert result.iloc[0]["match_status"] == "matched"
    assert result.iloc[0]["goodbooks_book_id"] == 1
    assert result.iloc[0]["match_method"] == "title"


def test_finds_related_alice_catalogue_entries():
    catalogue = pd.DataFrame(
        [
            {
                "book_id": 229,
                "title": "Alice's Adventures in Wonderland & Through the Looking-Glass",
                "original_title": "Alice's Adventures in Wonderland",
                "authors": "Lewis Carroll, John Tenniel, Martin Gardner",
            },
            {
                "book_id": 257,
                "title": "Alice in Wonderland",
                "original_title": None,
                "authors": "Jane Carruth, Lewis Carroll, Rene Cloke",
            },
            {
                "book_id": 1725,
                "title": "Alice's Adventures in Wonderland",
                "original_title": None,
                "authors": "Lewis Carroll, John Tenniel",
            },
            {
                "book_id": 333,
                "title": "Still Alice",
                "original_title": None,
                "authors": "Lisa Genova",
            },
            {
                "book_id": 500,
                "title": "The Hunting of the Snark",
                "original_title": None,
                "authors": "Lewis Carroll",
            },
            {
                "book_id": 1486,
                "title": "Through the Looking-Glass, and What Alice Found There",
                "original_title": None,
                "authors": "Lewis Carroll, John Tenniel, Peter Glassman",
            },
        ]
    )

    related = find_related_catalogue_books(
        "Alice's Adventures in Wonderland",
        "Lewis Carroll",
        catalogue,
    )

    assert related == {229, 257, 1725, 1486}


def test_related_books_require_shared_author():
    catalogue = pd.DataFrame(
        [
            {
                "book_id": 1,
                "title": "Alice in Wonderland",
                "original_title": None,
                "authors": "Different Author",
            },
        ]
    )

    related = find_related_catalogue_books(
        "Alice's Adventures in Wonderland",
        "Lewis Carroll",
        catalogue,
    )

    assert related == set()


def test_related_books_reject_invalid_threshold():
    with pytest.raises(ValueError):
        find_related_catalogue_books(
            "Alice",
            "Lewis Carroll",
            pd.DataFrame(),
            similarity_threshold=0,
        )
