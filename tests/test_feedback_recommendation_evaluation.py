import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from bookloop.training.feedback_recommendation_evaluation import (
    evaluate_feedback_recommendations,
)


@pytest.fixture
def evaluation_data():
    book_ids = [1, 2, 3, 4]

    catalogue = pd.DataFrame(
        {
            "book_id": book_ids,
            "authors": [
                "Author A",
                "Author A",
                "Author B",
                "Author B",
            ],
            "ratings_count": [1000, 900, 100, 80],
        }
    )

    # Books 1 and 2 are similar; books 3 and 4 are similar.
    item_tfidf = csr_matrix(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ]
    )

    baseline = {
        10: [0, 1],
        20: [2, 3],
    }

    feedback = {
        10: [0, 2],
        20: [1, 3],
    }

    relevant = {
        10: {1},
        20: {4},
    }

    return {
        "book_ids": book_ids,
        "catalogue": catalogue,
        "item_tfidf": item_tfidf,
        "baseline": baseline,
        "feedback": feedback,
        "relevant": relevant,
    }


def test_evaluates_baseline_and_feedback(evaluation_data):
    data = evaluation_data

    results = evaluate_feedback_recommendations(
        baseline_recommendations=data["baseline"],
        feedback_recommendations=data["feedback"],
        relevant_by_user=data["relevant"],
        book_ids=data["book_ids"],
        catalogue=data["catalogue"],
        item_tfidf=data["item_tfidf"],
        top_k=2,
    )

    assert set(results.index) == {"baseline", "feedback"}

    expected_columns = {
        "precision@2",
        "recall@2",
        "ndcg@2",
        "hit_rate@2",
        "evaluated_users",
        "unique_author_ratio",
        "author_concentration",
        "intra_list_similarity",
        "popularity_novelty",
        "catalogue_coverage",
        "recommendation_count",
    }

    assert expected_columns.issubset(results.columns)
    assert (results["evaluated_users"] == 2).all()
    assert (results["recommendation_count"] == 4).all()


def test_diversity_is_calculated_per_user(evaluation_data):
    data = evaluation_data

    results = evaluate_feedback_recommendations(
        baseline_recommendations=data["baseline"],
        feedback_recommendations=data["feedback"],
        relevant_by_user=data["relevant"],
        book_ids=data["book_ids"],
        catalogue=data["catalogue"],
        item_tfidf=data["item_tfidf"],
        top_k=2,
    )

    # Baseline puts similar books together for each user.
    # Feedback recommendations mix books from different groups.
    assert (
        results.loc["baseline", "intra_list_similarity"]
        > results.loc["feedback", "intra_list_similarity"]
    )


def test_catalogue_coverage_is_calculated_correctly(evaluation_data):
    data = evaluation_data

    results = evaluate_feedback_recommendations(
        baseline_recommendations=data["baseline"],
        feedback_recommendations=data["feedback"],
        relevant_by_user=data["relevant"],
        book_ids=data["book_ids"],
        catalogue=data["catalogue"],
        item_tfidf=data["item_tfidf"],
        top_k=2,
    )

    assert results["catalogue_coverage"].tolist() == [1.0, 1.0]


def test_rejects_different_evaluation_users(evaluation_data):
    data = evaluation_data

    feedback = {10: [0, 2]}

    with pytest.raises(ValueError, match="same users"):
        evaluate_feedback_recommendations(
            baseline_recommendations=data["baseline"],
            feedback_recommendations=feedback,
            relevant_by_user=data["relevant"],
            book_ids=data["book_ids"],
            catalogue=data["catalogue"],
            item_tfidf=data["item_tfidf"],
            top_k=2,
        )


def test_rejects_invalid_recommendation_index(evaluation_data):
    data = evaluation_data

    baseline = {
        10: [0, 99],
        20: [2, 3],
    }

    with pytest.raises(ValueError, match="invalid book index"):
        evaluate_feedback_recommendations(
            baseline_recommendations=baseline,
            feedback_recommendations=data["feedback"],
            relevant_by_user=data["relevant"],
            book_ids=data["book_ids"],
            catalogue=data["catalogue"],
            item_tfidf=data["item_tfidf"],
            top_k=2,
        )


def test_rejects_catalogue_missing_recommended_books(evaluation_data):
    data = evaluation_data
    catalogue = data["catalogue"].iloc[:-1].copy()

    with pytest.raises(ValueError, match="missing recommended books"):
        evaluate_feedback_recommendations(
            baseline_recommendations=data["baseline"],
            feedback_recommendations=data["feedback"],
            relevant_by_user=data["relevant"],
            book_ids=data["book_ids"],
            catalogue=catalogue,
            item_tfidf=data["item_tfidf"],
            top_k=2,
        )


def test_truncates_recommendations_to_top_k(evaluation_data):
    data = evaluation_data

    baseline = {
        10: [0, 1, 2],
        20: [2, 3, 0],
    }

    feedback = {
        10: [0, 2, 1],
        20: [1, 3, 2],
    }

    results = evaluate_feedback_recommendations(
        baseline_recommendations=baseline,
        feedback_recommendations=feedback,
        relevant_by_user=data["relevant"],
        book_ids=data["book_ids"],
        catalogue=data["catalogue"],
        item_tfidf=data["item_tfidf"],
        top_k=2,
    )

    assert (results["recommendation_count"] == 4).all()