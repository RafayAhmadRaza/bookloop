from bookloop.training.feedback_recommendation_evaluation import (
    split_user_feedback,
)
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from bookloop.training.feedback_recommendation_evaluation import (
    evaluate_feedback_recommendations,
)
from types import SimpleNamespace

from bookloop.training.feedback_recommendation_evaluation import (
    evaluate_individual_feedback_recommendations,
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







def test_splits_user_feedback_chronologically():
    events = [
        {
            "user_id": 1,
            "event_id": str(i),
            "feedback_type": feedback_type,
            "created_at": f"2026-12-{i:02d}T10:00:00",
        }
        for i, feedback_type in enumerate(
            ["like", "dislike", "like", "like", "not_interested"],
            start=1,
        )
    ]

    splits = split_user_feedback(
        events,
        train_fraction=0.6,
        min_train_events=3,
    )

    train, held_out = splits[1]

    assert len(train) == 3
    assert len(held_out) == 2
    assert [event["event_id"] for event in train] == ["1", "2", "3"]
    assert [event["event_id"] for event in held_out] == ["4", "5"]


def test_split_ignores_read_events():
    events = [
        {
            "user_id": 1,
            "event_id": str(i),
            "feedback_type": feedback_type,
            "created_at": f"2026-12-{i:02d}T10:00:00",
        }
        for i, feedback_type in enumerate(
            ["like", "read", "like", "like", "read", "like"],
            start=1,
        )
    ]

    splits = split_user_feedback(
        events,
        train_fraction=0.75,
        min_train_events=3,
    )

    train, held_out = splits[1]

    assert len(train) == 3
    assert len(held_out) == 1
    assert all(
        event["feedback_type"] != "read"
        for event in train + held_out
    )


def test_split_skips_users_without_held_out_likes():
    events = [
        {
            "user_id": 1,
            "event_id": str(i),
            "feedback_type": "like" if i < 4 else "dislike",
            "created_at": f"2026-12-{i:02d}T10:00:00",
        }
        for i in range(1, 6)
    ]

    splits = split_user_feedback(
        events,
        train_fraction=0.6,
        min_train_events=3,
    )

    assert 1 not in splits


def test_individual_feedback_evaluation_uses_only_training_events():
    book_ids = ["1", "2", "3", "4"]

    calls = []

    class FakeRecommender:
        user_to_idx = {"1": 0}
        book_to_idx = {
            book_id: index
            for index, book_id in enumerate(book_ids)
        }
        idx_to_book = {
            index: book_id
            for index, book_id in enumerate(book_ids)
        }
        user_item = csr_matrix((1, 4))
        book_tfidf = csr_matrix(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        )

        def recommend(
            self,
            user_id,
            top_n,
            exclude_book_ids,
            feedback_events,
        ):
            calls.append(feedback_events)

            ids = ["4", "3"] if feedback_events else ["2", "3"]

            return pd.DataFrame({"id": ids[:top_n]})

    events = [
        {
            "user_id": 1,
            "event_id": str(i),
            "book_id": "2" if i == 5 else str(i),
            "feedback_type": feedback_type,
            "created_at": f"2026-12-0{i}T10:00:00",
        }
        for i, feedback_type in enumerate(
            ["like", "dislike", "like", "like", "dislike"],
            start=1,
        )
    ]

    catalogue = pd.DataFrame(
        {
            "book_id": book_ids,
            "authors": ["A", "A", "B", "B"],
            "ratings_count": [1000, 900, 100, 80],
        }
    )

    results = evaluate_individual_feedback_recommendations(
        recommender=FakeRecommender(),
        feedback_events=events,
        catalogue=catalogue,
        top_k=2,
        train_fraction=0.6,
        min_train_events=3,
    )

    assert len(calls) == 2
    assert calls[0] == []
    assert len(calls[1]) == 3
    assert all(
        event["event_id"] not in {"4", "5"}
        for event in calls[1]
    )

    assert set(results.index) == {"baseline", "feedback"}



def test_individual_feedback_evaluation_measures_negative_exposure():
    book_ids = ["1", "2", "3", "4"]

    class FakeRecommender:
        user_to_idx = {"1": 0}
        book_to_idx = {
            book_id: index
            for index, book_id in enumerate(book_ids)
        }
        idx_to_book = {
            index: book_id
            for index, book_id in enumerate(book_ids)
        }
        user_item = csr_matrix((1, 4))
        book_tfidf = csr_matrix(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        )

        def recommend(
            self,
            user_id,
            top_n,
            exclude_book_ids,
            feedback_events,
        ):
            ids = ["4", "3"] if feedback_events else ["2", "3"]
            return pd.DataFrame({"id": ids[:top_n]})

    events = [
        {
            "user_id": 1,
            "event_id": str(i),
            "book_id": "2" if i == 5 else str(i),
            "feedback_type": feedback_type,
            "created_at": f"2026-12-0{i}T10:00:00",
        }
        for i, feedback_type in enumerate(
            ["like", "dislike", "like", "like", "dislike"],
            start=1,
        )
    ]

    catalogue = pd.DataFrame(
        {
            "book_id": book_ids,
            "authors": ["A", "A", "B", "B"],
            "ratings_count": [1000, 900, 100, 80],
        }
    )

    results = evaluate_individual_feedback_recommendations(
        recommender=FakeRecommender(),
        feedback_events=events,
        catalogue=catalogue,
        top_k=2,
        train_fraction=0.6,
        min_train_events=3,
    )

    assert results.loc["baseline", "negative_feedback_exposure"] == 0.5
    assert results.loc["feedback", "negative_feedback_exposure"] == 0.0
