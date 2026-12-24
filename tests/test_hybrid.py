import pytest

from bookloop.recommenders import HybridRecommender


@pytest.fixture(scope="module")
def recommender():
    """Load the production recommender once for the test module."""
    return HybridRecommender()


def test_recommender_loads(recommender):
    assert recommender.user_item.shape == (51291, 10000)
    assert recommender.item_similarity.shape == (10000, 10000)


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

    seen_book_ids = {
        recommender.idx_to_book[int(index)]
        for index in seen_indices
    }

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