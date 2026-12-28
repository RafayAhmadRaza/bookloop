import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from bookloop.recommenders.storygraph import (
    StoryGraphProfile,
    _diversify_recommendations,
    _is_collection_title,
)

class FakeRecommender:
    def __init__(self):
        self.book_ids = ["1", "2", "3", "4", "5"]
        self.item_tfidf = csr_matrix([
            [1.0, 0.0],  # 1: positive preference
            [0.0, 1.0],  # 2: negative preference
            [1.0, 0.0],  # 3: positive candidate
            [0.0, 1.0],  # 4: negative-only candidate
            [1.0, 1.0],  # 5: mixed candidate
        ])

        self.books = pd.DataFrame({
            "book_id": self.book_ids,
            "title": [
                "Positive history",
                "Negative history",
                "Positive candidate",
                "Negative candidate",
                "Mixed candidate",
            ],
        })


@pytest.fixture
def mapping():
    return pd.DataFrame([
        {
            "match_status": "matched",
            "goodbooks_book_id": 1,
            "read_status": "read",
            "star_rating": 5.0,
        },
        {
            "match_status": "matched",
            "goodbooks_book_id": 2,
            "read_status": "read",
            "star_rating": 1.0,
        },
        {
            "match_status": "matched",
            "goodbooks_book_id": 3,
            "read_status": "to-read",
            "star_rating": np.nan,
        },
        {
            "match_status": "matched",
            "goodbooks_book_id": 4,
            "read_status": "currently-reading",
            "star_rating": np.nan,
        },
    ])


def test_builds_positive_and_negative_profiles(mapping):
    profile = StoryGraphProfile(FakeRecommender(), mapping)

    assert profile.positive_indices == [0]
    assert profile.negative_indices == [1]

    assert np.linalg.norm(profile.positive_profile) == pytest.approx(1.0)
    assert np.linalg.norm(profile.negative_profile) == pytest.approx(1.0)


def test_excludes_all_matched_books(mapping):
    profile = StoryGraphProfile(FakeRecommender(), mapping)

    results = profile.recommend(top_n=10)

    assert set(results["book_id"]) == {"5"}
    assert not {"1", "2", "3", "4"} & set(results["book_id"])


def test_negative_profile_penalizes_similar_candidates(mapping):
    profile = StoryGraphProfile(FakeRecommender(), mapping)

    results = profile.recommend()

    mixed = results.loc[results["book_id"] == "5"].iloc[0]

    assert mixed["positive_score"] > 0
    assert mixed["negative_score"] > 0
    assert mixed["score"] < mixed["positive_score"]


def test_invalid_top_n(mapping):
    profile = StoryGraphProfile(FakeRecommender(), mapping)

    with pytest.raises(ValueError):
        profile.recommend(top_n=0)


def test_requires_positive_ratings(mapping):
    mapping = mapping.copy()
    mapping.loc[mapping["star_rating"].notna(), "star_rating"] = 2.0

    with pytest.raises(ValueError, match="No positive"):
        StoryGraphProfile(FakeRecommender(), mapping)



def test_diversification_enforces_author_limit():
    results = pd.DataFrame([
        {"title": "Book A", "authors": "Author One", "score": 0.9},
        {"title": "Book B", "authors": "Author One", "score": 0.8},
        {"title": "Book C", "authors": "Author One", "score": 0.7},
        {"title": "Book D", "authors": "Author Two", "score": 0.6},
    ])

    selected = _diversify_recommendations(results, top_n=3)

    assert selected["title"].tolist() == ["Book A", "Book B", "Book D"]


def test_diversification_enforces_series_limit():
    results = pd.DataFrame([
        {"title": f"Book A ({'Series One'}, #1)", "authors": "Author A", "score": 0.9},
        {"title": f"Book B ({'Series One'}, #2)", "authors": "Author B", "score": 0.8},
        {"title": f"Book C ({'Series One'}, #3)", "authors": "Author C", "score": 0.7},
        {"title": "Standalone Book", "authors": "Author D", "score": 0.6},
    ])

    selected = _diversify_recommendations(results, top_n=3)

    assert len(selected) == 3
    assert selected["title"].tolist() == [
        "Book A (Series One, #1)",
        "Book B (Series One, #2)",
        "Standalone Book",
    ]


def test_diversification_preserves_score_order():
    results = pd.DataFrame([
        {"title": "Book A", "authors": "Author A", "score": 0.9},
        {"title": "Book B", "authors": "Author B", "score": 0.7},
        {"title": "Book C", "authors": "Author C", "score": 0.5},
    ])

    selected = _diversify_recommendations(results, top_n=3)

    assert selected["score"].tolist() == [0.9, 0.7, 0.5]


def test_diversification_relaxes_limits_to_fill_top_n():
    results = pd.DataFrame([
        {"title": f"Book {i} (Same Series, #{i})",
         "authors": "Same Author", "score": 1.0 - i * 0.1}
        for i in range(1, 4)
    ])

    selected = _diversify_recommendations(results, top_n=3)

    assert len(selected) == 3
    assert selected["title"].tolist() == [
        "Book 1 (Same Series, #1)",
        "Book 2 (Same Series, #2)",
        "Book 3 (Same Series, #3)",
    ]

def test_diversification_counts_all_credited_authors():
    results = pd.DataFrame([
        {
            "title": "Book A",
            "authors": "Author One, J.K. Rowling",
            "score": 0.9,
        },
        {
            "title": "Book B",
            "authors": "Author Two, J.K. Rowling",
            "score": 0.8,
        },
        {
            "title": "Book C",
            "authors": "J.K. Rowling",
            "score": 0.7,
        },
        {
            "title": "Book D",
            "authors": "Author Four",
            "score": 0.6,
        },
    ])

    selected = _diversify_recommendations(results, top_n=3)

    assert selected["title"].tolist() == [
        "Book A",
        "Book B",
        "Book D",
    ]


@pytest.mark.parametrize(
    "title",
    [
        "Harry Potter Boxed Set",
        "Harry Potter Boxset (Harry Potter, #1-7)",
        "Harry Potter Collection (Harry Potter, #1-6)",
        "The Complete Series Omnibus",
        "Books 1-5 Collection",
    ],
)
def test_identifies_book_collections(title):
    assert _is_collection_title(title)


@pytest.mark.parametrize(
    "title",
    [
        "The Golden Compass (His Dark Materials, #1)",
        "Howl's Moving Castle",
        "A Wrinkle in Time",
        "The Hobbit",
    ],
)
def test_preserves_individual_books(title):
    assert not _is_collection_title(title)


def test_excludes_alternate_editions_of_read_books(mapping):
    recommender = FakeRecommender()
    recommender.books = pd.DataFrame({
        "book_id": ["1", "2", "3", "4", "5"],
        "title": [
            "Alice's Adventures in Wonderland",
            "Negative history",
            "Alice in Wonderland",
            "Negative candidate",
            "Mixed candidate",
        ],
        "original_title": [None] * 5,
        "authors": [
            "Lewis Carroll",
            "Negative Author",
            "Lewis Carroll",
            "Negative Author",
            "Mixed Author",
        ],
    })

    mapping = mapping.copy()
    mapping.loc[0, "storygraph_title"] = (
        "Alice's Adventures in Wonderland"
    )
    mapping.loc[0, "storygraph_author"] = "Lewis Carroll"

    profile = StoryGraphProfile(recommender, mapping)

    assert 0 in profile.excluded_indices
    assert 2 in profile.excluded_indices
