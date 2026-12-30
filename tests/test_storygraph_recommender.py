import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from bookloop.recommenders.storygraph import (
    StoryGraphProfile,
    _diversify_recommendations,
    _is_collection_title,
    _private_book_id,
)


class FakeRecommender:
    def __init__(self):
        self.book_ids = ["1", "2", "3", "4", "5"]
        self.item_tfidf = csr_matrix(
            [
                [1.0, 0.0],  # 1: positive preference
                [0.0, 1.0],  # 2: negative preference
                [1.0, 0.0],  # 3: positive candidate
                [0.0, 1.0],  # 4: negative-only candidate
                [1.0, 1.0],  # 5: mixed candidate
            ]
        )

        self.books = pd.DataFrame(
            {
                "book_id": self.book_ids,
                "title": [
                    "Positive history",
                    "Negative history",
                    "Positive candidate",
                    "Negative candidate",
                    "Mixed candidate",
                ],
                "authors": [
                    "Positive Author",
                    "Negative Author",
                    "Candidate Author",
                    "Another Author",
                    "Mixed Author",
                ],
            }
        )


@pytest.fixture
def mapping():
    return pd.DataFrame(
        [
            {
                "match_status": "matched",
                "goodbooks_book_id": 1,
                "read_status": "read",
                "star_rating": 5.0,
                "storygraph_title": "Positive history",
                "storygraph_author": "Positive Author",
            },
            {
                "match_status": "matched",
                "goodbooks_book_id": 2,
                "read_status": "read",
                "star_rating": 1.0,
                "storygraph_title": "Positive history",
                "storygraph_author": "Positive Author",
            },
            {
                "match_status": "matched",
                "goodbooks_book_id": 3,
                "read_status": "to-read",
                "star_rating": np.nan,
                "storygraph_title": "Positive history",
                "storygraph_author": "Positive Author",
            },
            {
                "match_status": "matched",
                "goodbooks_book_id": 4,
                "read_status": "currently-reading",
                "star_rating": np.nan,
                "storygraph_title": "Positive history",
                "storygraph_author": "Positive Author",
            },
        ]
    )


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
    results = pd.DataFrame(
        [
            {"title": "Book A", "authors": "Author One", "score": 0.9},
            {"title": "Book B", "authors": "Author One", "score": 0.8},
            {"title": "Book C", "authors": "Author One", "score": 0.7},
            {"title": "Book D", "authors": "Author Two", "score": 0.6},
        ]
    )

    selected = _diversify_recommendations(results, top_n=3)

    assert selected["title"].tolist() == ["Book A", "Book B", "Book D"]


def test_diversification_enforces_series_limit():
    results = pd.DataFrame(
        [
            {
                "title": f"Book A ({'Series One'}, #1)",
                "authors": "Author A",
                "score": 0.9,
            },
            {
                "title": f"Book B ({'Series One'}, #2)",
                "authors": "Author B",
                "score": 0.8,
            },
            {
                "title": f"Book C ({'Series One'}, #3)",
                "authors": "Author C",
                "score": 0.7,
            },
            {"title": "Standalone Book", "authors": "Author D", "score": 0.6},
        ]
    )

    selected = _diversify_recommendations(results, top_n=3)

    assert len(selected) == 3
    assert selected["title"].tolist() == [
        "Book A (Series One, #1)",
        "Book B (Series One, #2)",
        "Standalone Book",
    ]


def test_diversification_preserves_score_order():
    results = pd.DataFrame(
        [
            {"title": "Book A", "authors": "Author A", "score": 0.9},
            {"title": "Book B", "authors": "Author B", "score": 0.7},
            {"title": "Book C", "authors": "Author C", "score": 0.5},
        ]
    )

    selected = _diversify_recommendations(results, top_n=3)

    assert selected["score"].tolist() == [0.9, 0.7, 0.5]


def test_diversification_relaxes_limits_to_fill_top_n():
    results = pd.DataFrame(
        [
            {
                "title": f"Book {i} (Same Series, #{i})",
                "authors": "Same Author",
                "score": 1.0 - i * 0.1,
            }
            for i in range(1, 4)
        ]
    )

    selected = _diversify_recommendations(results, top_n=3)

    assert len(selected) == 3
    assert selected["title"].tolist() == [
        "Book 1 (Same Series, #1)",
        "Book 2 (Same Series, #2)",
        "Book 3 (Same Series, #3)",
    ]


def test_diversification_counts_all_credited_authors():
    results = pd.DataFrame(
        [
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
        ]
    )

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
    recommender.books = pd.DataFrame(
        {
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
        }
    )

    mapping = mapping.copy()
    mapping.loc[0, "storygraph_title"] = "Alice's Adventures in Wonderland"
    mapping.loc[0, "storygraph_author"] = "Lewis Carroll"

    profile = StoryGraphProfile(recommender, mapping)

    assert 0 in profile.excluded_indices
    assert 2 in profile.excluded_indices


def test_unmatched_positive_book_contributes_to_profile(mapping):
    mapping = mapping.copy()

    mapping.loc[len(mapping)] = {
        "match_status": "unmatched",
        "goodbooks_book_id": None,
        "storygraph_title": "Positive candidate",
        "storygraph_author": "Candidate Author",
        "read_status": "read",
        "star_rating": 5.0,
    }

    profile = StoryGraphProfile(FakeRecommender(), mapping)

    assert len(profile.positive_indices) == 1
    assert len(profile.positive_text_signals) == 2


def test_ambiguous_negative_book_contributes_to_profile(mapping):
    mapping = mapping.copy()

    mapping.loc[len(mapping)] = {
        "match_status": "ambiguous",
        "goodbooks_book_id": None,
        "storygraph_title": "Negative candidate",
        "storygraph_author": "Another Author",
        "read_status": "read",
        "star_rating": 1.0,
    }

    profile = StoryGraphProfile(FakeRecommender(), mapping)

    assert len(profile.negative_text_signals) == 2


def test_unmatched_to_read_book_becomes_private_candidate(mapping):
    recommender = FakeRecommender()

    candidate = mapping.iloc[0].copy()
    candidate["match_status"] = "unmatched"
    candidate["goodbooks_book_id"] = None
    candidate["storygraph_title"] = "Candidate Book"
    candidate["storygraph_author"] = "Positive Author"
    candidate["read_status"] = "to-read"

    mapping = pd.concat(
        [mapping, pd.DataFrame([candidate])],
        ignore_index=True,
    )

    profile = StoryGraphProfile(recommender, mapping)

    assert len(profile.private_candidates) == 1
    assert profile.private_candidates[0]["title"] == "Candidate Book"
    assert profile.private_candidates[0]["source"] == "storygraph"


def test_currently_reading_book_is_not_private_candidate(mapping):
    recommender = FakeRecommender()

    candidate = mapping.iloc[0].copy()
    candidate["match_status"] = "unmatched"
    candidate["goodbooks_book_id"] = None
    candidate["storygraph_title"] = "Currently Reading Book"
    candidate["storygraph_author"] = "Positive Author"
    candidate["read_status"] = "currently-reading"

    mapping = pd.concat(
        [mapping, pd.DataFrame([candidate])],
        ignore_index=True,
    )

    profile = StoryGraphProfile(recommender, mapping)

    assert profile.private_candidates == []


def test_private_candidates_appear_in_recommendations(mapping):
    recommender = FakeRecommender()

    candidate = mapping.iloc[0].copy()
    candidate["match_status"] = "unmatched"
    candidate["goodbooks_book_id"] = None
    candidate["storygraph_title"] = "Candidate Book"
    candidate["storygraph_author"] = "Positive Author"
    candidate["read_status"] = "to-read"

    mapping = pd.concat(
        [mapping, pd.DataFrame([candidate])],
        ignore_index=True,
    )

    profile = StoryGraphProfile(recommender, mapping)
    results = profile.recommend(top_n=10)

    private_results = results[results["source"] == "storygraph"]

    assert not private_results.empty
    assert private_results.iloc[0]["private_book_id"].startswith("storygraph:")


def test_like_feedback_adds_positive_text_signal(mapping):
    profile = StoryGraphProfile(
        FakeRecommender(),
        mapping,
        feedback_events=[
            {
                "book_id": "1",
                "feedback_type": "like",
            }
        ],
    )

    assert any(
        signal["title"] == "Positive history" and signal["weight"] == 1.0
        for signal in profile.positive_text_signals
    )


def test_dislike_feedback_adds_negative_text_signal(mapping):
    profile = StoryGraphProfile(
        FakeRecommender(),
        mapping,
        feedback_events=[
            {
                "book_id": "2",
                "feedback_type": "dislike",
            }
        ],
    )

    assert any(
        signal["title"] == "Negative history" and signal["weight"] == 1.0
        for signal in profile.negative_text_signals
    )


def test_not_interested_feedback_has_lower_weight(mapping):
    profile = StoryGraphProfile(
        FakeRecommender(),
        mapping,
        feedback_events=[
            {
                "book_id": "3",
                "feedback_type": "not_interested",
            }
        ],
    )

    assert any(signal["weight"] == 0.5 for signal in profile.negative_text_signals)


def test_positive_feedback_alone_can_build_profile(mapping):
    mapping = mapping.copy()
    mapping["star_rating"] = 3.0

    profile = StoryGraphProfile(
        FakeRecommender(),
        mapping,
        feedback_events=[
            {
                "book_id": "1",
                "feedback_type": "like",
            }
        ],
    )

    assert profile.positive_text_signals
    assert profile.positive_text_signals[-1]["weight"] == 1.0


def test_private_book_id_normalizes_isbn10_and_isbn13():
    isbn10_id = _private_book_id(
        "Example Book",
        "Example Author",
        "0306406152",
    )
    isbn13_id = _private_book_id(
        "Example Book",
        "Example Author",
        "9780306406157",
    )

    assert isbn10_id == isbn13_id


def test_private_book_id_is_stable_without_isbn():
    first_id = _private_book_id(
        "The Hobbit",
        "J. R. R. Tolkien",
        None,
    )
    second_id = _private_book_id(
        "The Hobbit",
        "J. R. R. Tolkien",
        None,
    )

    assert first_id == second_id
    assert first_id.startswith("storygraph:")


def test_private_book_id_differs_for_different_books():
    first_id = _private_book_id(
        "The Hobbit",
        "J. R. R. Tolkien",
        None,
    )
    second_id = _private_book_id(
        "The Fellowship of the Ring",
        "J. R. R. Tolkien",
        None,
    )

    assert first_id != second_id


def test_private_book_feedback_survives_import_row_reordering(mapping):
    candidate = mapping.iloc[0].copy()
    candidate["match_status"] = "unmatched"
    candidate["goodbooks_book_id"] = None
    candidate["storygraph_title"] = "Private Candidate"
    candidate["storygraph_author"] = "Private Author"
    candidate["storygraph_isbn"] = "0306406152"
    candidate["read_status"] = "to-read"

    first_import = pd.concat(
        [mapping, pd.DataFrame([candidate])],
        ignore_index=True,
    )

    first_profile = StoryGraphProfile(
        FakeRecommender(),
        first_import,
    )

    private_book_id = first_profile.private_candidates[0]["private_book_id"]

    # Simulate a re-import where the CSV rows have changed order.
    second_import = first_import.iloc[::-1].reset_index(drop=True)

    second_profile = StoryGraphProfile(
        FakeRecommender(),
        second_import,
        feedback_events=[
            {
                "book_id": private_book_id,
                "feedback_type": "like",
            }
        ],
    )

    assert any(
        signal["title"] == "Private Candidate" and signal["weight"] == 1.0
        for signal in second_profile.positive_text_signals
    )


def test_duplicate_private_candidates_are_deduplicated(mapping):
    candidate = mapping.iloc[0].copy()
    candidate["match_status"] = "unmatched"
    candidate["goodbooks_book_id"] = None
    candidate["storygraph_title"] = "Duplicate Book"
    candidate["storygraph_author"] = "Example Author"
    candidate["storygraph_isbn"] = "0306406152"
    candidate["read_status"] = "to-read"

    duplicate = candidate.copy()

    duplicate["storygraph_row"] = 99

    mapping = pd.concat(
        [mapping, pd.DataFrame([candidate, duplicate])],
        ignore_index=True,
    )

    profile = StoryGraphProfile(FakeRecommender(), mapping)

    assert len(profile.private_candidates) == 1
    assert profile.private_candidates[0]["title"] == "Duplicate Book"


def test_duplicate_private_candidates_without_isbn_are_deduplicated(mapping):
    candidate = mapping.iloc[0].copy()
    candidate["match_status"] = "unmatched"
    candidate["goodbooks_book_id"] = None
    candidate["storygraph_title"] = "The Hobbit"
    candidate["storygraph_author"] = "J. R. R. Tolkien"
    candidate["storygraph_isbn"] = None
    candidate["read_status"] = "to-read"

    duplicate = candidate.copy()
    duplicate["storygraph_title"] = " the hobbit "
    duplicate["storygraph_author"] = "J. R. R. Tolkien"

    mapping = pd.concat(
        [mapping, pd.DataFrame([candidate, duplicate])],
        ignore_index=True,
    )

    profile = StoryGraphProfile(FakeRecommender(), mapping)

    assert len(profile.private_candidates) == 1


def test_text_only_profile_does_not_average_empty_tag_channel(mapping):
    mapping = mapping.copy()
    mapping["star_rating"] = 3.5

    profile = StoryGraphProfile(
        FakeRecommender(),
        mapping,
        feedback_events=[
            {
                "book_id": "1",
                "feedback_type": "like",
            }
        ],
    )

    scores = np.asarray(
        profile.text_item_matrix @ profile.positive_text_profile
    ).ravel()

    # With no positive tag profile, the combined scores
    # should equal the text scores, not half of them.
    results = profile.recommend(top_n=10)

    assert profile.positive_indices == []
    assert profile.positive_text_profile is not None

    goodbooks_results = results[results["source"] == "goodbooks"]

    for _, row in goodbooks_results.iterrows():
        index = profile.book_to_index[str(int(row["book_id"]))]
        assert row["score"] == pytest.approx(scores[index])


def test_negative_text_only_profile_does_not_average_empty_tag_channel(mapping):
    mapping = mapping.copy()
    mapping["star_rating"] = 3.5

    profile = StoryGraphProfile(
        FakeRecommender(),
        mapping,
        feedback_events=[
            {
                "book_id": "1",
                "feedback_type": "dislike",
            },
            {
                "book_id": "2",
                "feedback_type": "like",
            },
        ],
    )

    scores = np.asarray(
        profile.text_item_matrix @ profile.negative_text_profile
    ).ravel()

    results = profile.recommend(top_n=10)

    assert profile.negative_indices == []
    assert profile.negative_text_profile is not None

    goodbooks_results = results[results["source"] == "goodbooks"]

    for _, row in goodbooks_results.iterrows():
        index = profile.book_to_index[str(int(row["book_id"]))]
        assert row["negative_score"] == pytest.approx(scores[index])
