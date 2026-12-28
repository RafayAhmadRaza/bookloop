
import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye

from bookloop.training.evaluation import (
    evaluate_weight_grid,
    recommend_with_cf_weight,
)


def test_recommendations_exclude_seen_books_without_feedback():
    user_item = csr_matrix([[1.0, 0.0, 0.0, 0.0]])

    recommendations = recommend_with_cf_weight(
        user_idx=0,
        cf_scores=np.array([1.0, 0.5, 0.3, 0.2]),
        content_scores=np.array([1.0, 0.4, 0.6, 0.2]),
        cf_weight=0.5,
        user_item=user_item,
        popularity=np.zeros(4),
        k=3,
    )

    assert 0 not in recommendations
    assert len(recommendations) == 3


def test_feedback_scores_influence_recommendation_ranking():
    user_item = csr_matrix([[1.0, 0.0, 0.0, 0.0]])

    common_args = {
        "user_idx": 0,
        "cf_scores": np.array([1.0, 0.1, 0.1, 0.1]),
        "content_scores": np.array([1.0, 0.1, 0.1, 0.1]),
        "cf_weight": 0.5,
        "user_item": user_item,
        "popularity": np.zeros(4),
        "k": 2,
    }

    baseline = recommend_with_cf_weight(**common_args)

    feedback = recommend_with_cf_weight(
        **common_args,
        feedback_scores=np.array([0.0, 0.0, 1.0, 0.0]),
        feedback_weight=0.5,
    )

    assert 0 not in feedback
    assert feedback[0] == 2
    assert not np.array_equal(baseline, feedback)


def test_feedback_weight_requires_feedback_scores():
    with pytest.raises(ValueError, match="feedback_scores are required"):
        recommend_with_cf_weight(
            user_idx=0,
            cf_scores=np.ones(3),
            content_scores=np.ones(3),
            cf_weight=0.5,
            user_item=csr_matrix((1, 3)),
            popularity=np.zeros(3),
            feedback_weight=0.1,
        )


def _evaluation_inputs():
    return {
        "weight_values": [0.5],
        "evaluation_user_ids": [10],
        "relevant_map": {10: {2}},
        "user_to_idx": {10: 0},
        "user_item": csr_matrix([[1.0, 0.0, 0.0, 0.0]]),
        "item_similarity": eye(4, format="csr"),
        "item_tfidf": eye(4, format="csr"),
        "book_ids": [1, 2, 3, 4],
        "popularity": np.zeros(4),
        "batch_size": 1,
        "top_k": 2,
    }


def test_evaluate_weight_grid_returns_two_values_without_feedback():
    results, recommendations = evaluate_weight_grid(
        **_evaluation_inputs()
    )

    assert len(results) == 1
    assert 0.5 in recommendations
    assert set(recommendations[0.5]) == {10}


def test_evaluate_weight_grid_returns_feedback_recommendations():
    results, baseline, feedback = evaluate_weight_grid(
        **_evaluation_inputs(),
        feedback_scores=np.array([0.0, 0.0, 1.0, 0.0]),
        feedback_weight=0.1,
    )

    assert len(results) == 1
    assert set(baseline[0.5]) == {10}
    assert set(feedback) == {10}
    assert 0 not in feedback[10]
    assert feedback[10][0] == 2


@pytest.mark.parametrize("feedback_weight", [-0.1, 1.0, 1.5])
def test_evaluate_weight_grid_rejects_invalid_feedback_weight(
    feedback_weight,
):
    with pytest.raises(ValueError, match="feedback_weight"):
        evaluate_weight_grid(
            **_evaluation_inputs(),
            feedback_scores=np.ones(4),
            feedback_weight=feedback_weight,
        )


def test_evaluate_weight_grid_rejects_missing_feedback_scores():
    with pytest.raises(ValueError, match="feedback_scores are required"):
        evaluate_weight_grid(
            **_evaluation_inputs(),
            feedback_weight=0.1,
        )


def test_evaluate_weight_grid_rejects_wrong_feedback_score_shape():
    with pytest.raises(ValueError, match="catalogue size"):
        evaluate_weight_grid(
            **_evaluation_inputs(),
            feedback_scores=np.ones(3),
            feedback_weight=0.1,
        )


def test_evaluate_weight_grid_rejects_nonfinite_feedback_scores():
    with pytest.raises(ValueError, match="finite"):
        evaluate_weight_grid(
            **_evaluation_inputs(),
            feedback_scores=np.array([0.0, 0.0, np.nan, 0.0]),
            feedback_weight=0.1,
        )


def test_evaluate_weight_grid_requires_one_cf_weight_for_feedback():
    inputs = _evaluation_inputs()
    inputs["weight_values"] = [0.3, 0.5, 0.7]

    with pytest.raises(ValueError, match="exactly one CF weight"):
        evaluate_weight_grid(
            **inputs,
            feedback_scores=np.ones(4),
            feedback_weight=0.1,
        )
