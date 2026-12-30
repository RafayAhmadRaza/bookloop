import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from bookloop.recommenders import HybridRecommender


@pytest.fixture(scope="module")
def recommender():
    """Load the production recommender once for the test module."""
    return HybridRecommender()


@pytest.fixture
def small_recommender(tmp_path):
    """Build a small recommender with deterministic artifacts."""

    artifact_dir = tmp_path / "hybrid"
    artifact_dir.mkdir()

    (artifact_dir / "user_to_idx.json").write_text(
        '{"1": 0}',
        encoding="utf-8",
    )
    (artifact_dir / "book_to_idx.json").write_text(
        '{"101": 0, "102": 1, "103": 2}',
        encoding="utf-8",
    )

    save_npz(
        artifact_dir / "user_item_matrix.npz",
        csr_matrix([[1, 0, 0]]),
    )
    save_npz(
        artifact_dir / "item_similarity.npz",
        csr_matrix(np.eye(3)),
    )
    save_npz(
        artifact_dir / "content_profiles.npz",
        csr_matrix([[1.0, 0.0]]),
    )
    save_npz(
        artifact_dir / "book_tfidf_matrix.npz",
        csr_matrix(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.5],
            ]
        ),
    )

    pd.DataFrame(
        {
            "id": [101, 102, 103],
            "title": ["Book A", "Book B", "Book C"],
            "authors": ["Author A", "Author B", "Author C"],
            "average_rating": [4.0, 4.1, 4.2],
        }
    ).to_csv(artifact_dir / "books_metadata.csv", index=False)

    return artifact_dir


def test_recommender_loads(recommender):
    assert recommender.user_item.shape[0] == len(recommender.user_to_idx)
    assert recommender.user_item.shape[1] == len(recommender.book_to_idx)

    assert recommender.item_similarity.shape == (
        len(recommender.book_to_idx),
        len(recommender.book_to_idx),
    )


def test_recommendations_return_expected_columns(recommender):
    results = recommender.recommend(user_id=1, top_n=10)

    expected_columns = {
        "id",
        "title",
        "authors",
        "average_rating",
        "score",
    }

    assert len(results) == 10
    assert expected_columns.issubset(results.columns)


def test_recommendations_are_sorted(recommender):
    results = recommender.recommend(user_id=1, top_n=10)

    scores = results["score"].tolist()

    assert scores == sorted(scores, reverse=True)


def test_seen_books_are_excluded(recommender):
    user_id = "1"
    user_idx = recommender.user_to_idx[user_id]

    seen_indices = recommender.user_item[user_idx].indices

    seen_book_ids = {recommender.idx_to_book[int(index)] for index in seen_indices}

    results = recommender.recommend(user_id=1, top_n=10)
    recommended_ids = set(results["id"].astype(str))

    assert seen_book_ids.isdisjoint(recommended_ids)


def test_unknown_user_raises_error(recommender):
    with pytest.raises(ValueError, match="Unknown user ID"):
        recommender.recommend(user_id=999999999)


@pytest.mark.parametrize("top_n", [0, -1, -10])
def test_invalid_top_n_raises_error(recommender, top_n):
    with pytest.raises(ValueError, match="top_n must be greater than zero"):
        recommender.recommend(user_id=1, top_n=top_n)


def test_invalid_weights_raise_error():
    with pytest.raises(ValueError, match="weights must sum to 1"):
        HybridRecommender(cf_weight=0.7, content_weight=0.4)


def test_feedback_scores_align_by_book_id(small_recommender, tmp_path):
    scores_path = tmp_path / "feedback.csv"

    # Deliberately use a different row order.
    pd.DataFrame(
        {
            "book_id": [103, 101, 102],
            "preference_score": [0.9, 0.2, 0.5],
        }
    ).to_csv(scores_path, index=False)

    recommender = HybridRecommender(
        artifact_dir=small_recommender,
        feedback_scores_path=scores_path,
        feedback_weight=0.1,
    )

    assert np.allclose(
        recommender.feedback_scores,
        [0.2, 0.5, 0.9],
    )


def test_feedback_scores_reject_missing_book_ids(small_recommender, tmp_path):
    scores_path = tmp_path / "feedback.csv"

    pd.DataFrame(
        {
            "book_id": [101, 102],
            "preference_score": [0.2, 0.5],
        }
    ).to_csv(scores_path, index=False)

    with pytest.raises(ValueError, match="catalogues do not match"):
        HybridRecommender(
            artifact_dir=small_recommender,
            feedback_scores_path=scores_path,
            feedback_weight=0.1,
        )


def test_feedback_scores_reject_duplicate_book_ids(small_recommender, tmp_path):
    scores_path = tmp_path / "feedback.csv"

    pd.DataFrame(
        {
            "book_id": [101, 101, 102, 103],
            "preference_score": [0.2, 0.3, 0.5, 0.9],
        }
    ).to_csv(scores_path, index=False)

    with pytest.raises(ValueError, match="duplicate book IDs"):
        HybridRecommender(
            artifact_dir=small_recommender,
            feedback_scores_path=scores_path,
            feedback_weight=0.1,
        )


def test_feedback_scores_reject_invalid_values(small_recommender, tmp_path):
    scores_path = tmp_path / "feedback.csv"

    pd.DataFrame(
        {
            "book_id": [101, 102, 103],
            "preference_score": [0.2, float("nan"), 0.9],
        }
    ).to_csv(scores_path, index=False)

    with pytest.raises(ValueError, match="non-finite values"):
        HybridRecommender(
            artifact_dir=small_recommender,
            feedback_scores_path=scores_path,
            feedback_weight=0.1,
        )


def test_feedback_weight_requires_score_path():
    with pytest.raises(ValueError, match="feedback_scores_path is required"):
        HybridRecommender(feedback_weight=0.1)


def test_feedback_weight_rejects_invalid_values():
    for weight in [-0.1, 1.0, 1.5]:
        with pytest.raises(ValueError, match="feedback_weight"):
            HybridRecommender(feedback_weight=weight)


def test_feedback_scores_influence_ranking_and_exclude_seen_books(
    small_recommender,
    tmp_path,
):
    scores_path = tmp_path / "feedback.csv"

    pd.DataFrame(
        {
            "book_id": [101, 102, 103],
            "preference_score": [1.0, 0.1, 0.9],
        }
    ).to_csv(scores_path, index=False)

    recommender = HybridRecommender(
        artifact_dir=small_recommender,
        feedback_scores_path=scores_path,
        feedback_weight=0.8,
    )

    results = recommender.recommend(user_id=1, top_n=2)

    # Book 101 was already seen.
    assert "101" not in set(results["id"].astype(str))

    # Feedback favours book 103 over book 102.
    assert results.iloc[0]["id"] == 103
    assert results.iloc[1]["id"] == 102

    assert results["score"].is_monotonic_decreasing


@pytest.mark.parametrize(
    ("cf_weight", "content_weight"),
    [
        (-0.1, 1.1),
        (1.1, -0.1),
        (float("nan"), 0.5),
        (float("inf"), 0.0),
        (0.5, float("nan")),
        (0.0, float("inf")),
    ],
)
def test_invalid_cf_content_weights_raise_error(cf_weight, content_weight):
    with pytest.raises(ValueError):
        HybridRecommender(
            cf_weight=cf_weight,
            content_weight=content_weight,
        )


@pytest.mark.parametrize(
    "feedback_weight",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_feedback_weight_raises_error(feedback_weight):
    with pytest.raises(ValueError, match="feedback_weight"):
        HybridRecommender(feedback_weight=feedback_weight)


def test_recommend_excludes_additional_book_ids(recommender):
    baseline = recommender.recommend(user_id=1, top_n=10)

    excluded_book_id = str(baseline.iloc[0]["id"])

    results = recommender.recommend(
        user_id=1,
        top_n=10,
        exclude_book_ids={excluded_book_id},
    )

    assert excluded_book_id not in results["id"].astype(str).tolist()


def test_personal_feedback_scores_favour_similar_books(small_recommender):
    recommender = HybridRecommender(artifact_dir=small_recommender)

    scores = recommender._personal_feedback_scores(
        [
            {"book_id": "101", "feedback_type": "like"},
        ]
    )

    assert scores.shape == (3,)
    assert scores[0] == pytest.approx(1.0)
    assert scores[2] > scores[1]
    assert np.all(scores >= 0)
    assert np.all(scores <= 1)


def test_personal_feedback_scores_account_for_negative_feedback(
    small_recommender,
):
    recommender = HybridRecommender(artifact_dir=small_recommender)

    scores = recommender._personal_feedback_scores(
        [
            {"book_id": "101", "feedback_type": "like"},
            {"book_id": "102", "feedback_type": "dislike"},
        ]
    )

    assert scores[0] > scores[1]
    assert scores[2] == pytest.approx(0.0)


def test_personal_feedback_scores_ignore_read_and_unknown_books(
    small_recommender,
):
    recommender = HybridRecommender(artifact_dir=small_recommender)

    scores = recommender._personal_feedback_scores(
        [
            {"book_id": "101", "feedback_type": "read"},
            {"book_id": "999", "feedback_type": "like"},
        ]
    )

    assert scores is None


def test_personal_feedback_scores_return_none_for_empty_events(
    small_recommender,
):
    recommender = HybridRecommender(artifact_dir=small_recommender)

    assert recommender._personal_feedback_scores([]) is None
