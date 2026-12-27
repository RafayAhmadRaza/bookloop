import pandas as pd

from bookloop.data.storygraph import (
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
    storygraph = pd.DataFrame([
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
    ])

    goodbooks = pd.DataFrame([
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
    ])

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

    storygraph = pd.DataFrame([
        {
            "Title": "Unique Title",
            "Authors": "Author One",
            "ISBN/UID": None,
            "Read Status": "read",
            "Star Rating": 5.0,
        }
    ])

    goodbooks = pd.DataFrame([
        {
            "book_id": 1,
            "title": "Unique Title",
            "original_title": None,
            "authors": "Author One",
            "isbn": None,
            "isbn13": None,
        }
    ])

    result = match_storygraph_data(storygraph, goodbooks)

    assert len(result) == 1
    assert result.iloc[0]["match_status"] == "matched"
    assert result.iloc[0]["goodbooks_book_id"] == 1
    assert result.iloc[0]["match_method"] == "title"