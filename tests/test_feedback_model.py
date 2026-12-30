import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from bookloop.training.feedback_model import (
    aggregate_book_feedback,
    evaluate_feedback_classifier,
    fit_final_feedback_classifier,
    prepare_feedback_training_data,
    score_catalogue,
    train_feedback_classifier,
)


def test_aggregate_book_feedback():
    feedback = pd.DataFrame(
        {
            "book_id": ["A", "A", "A", "B", "B", "C"],
            "preference": [1, 1, -1, -1, -1, 1],
        }
    )

    result = aggregate_book_feedback(feedback)

    assert result["book_id"].tolist() == ["A", "B", "C"]
    assert result["label"].tolist() == [1, 0, 1]
    assert result["feedback_count"].tolist() == [3, 2, 1]
    assert result["sample_weight"].tolist() == pytest.approx([1 / 3, 1, 1])


def test_aggregate_book_feedback_excludes_conflicting_books():
    feedback = pd.DataFrame(
        {
            "book_id": ["A", "A"],
            "preference": [1, -1],
        }
    )

    result = aggregate_book_feedback(feedback)

    assert result.empty


def test_aggregate_book_feedback_handles_empty_input():
    feedback = pd.DataFrame(columns=["book_id", "preference"])

    result = aggregate_book_feedback(feedback)

    assert result.empty
    assert "sample_weight" in result.columns


def test_aggregate_book_feedback_rejects_invalid_preferences():
    feedback = pd.DataFrame(
        {
            "book_id": ["A"],
            "preference": [0],
        }
    )

    with pytest.raises(ValueError, match="either -1 or 1"):
        aggregate_book_feedback(feedback)


def test_prepare_feedback_training_data_maps_books():
    aggregated = pd.DataFrame(
        {
            "book_id": ["B", "C"],
            "feedback_count": [2, 1],
            "mean_preference": [-1.0, 1.0],
            "label": [0, 1],
            "sample_weight": [1.0, 1.0],
        }
    )

    item_tfidf = csr_matrix(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
        ]
    )

    result = prepare_feedback_training_data(
        aggregated_feedback=aggregated,
        item_tfidf=item_tfidf,
        book_ids=np.array(["A", "B", "C"]),
    )

    assert result["book_ids"] == ["B", "C"]
    assert result["y"].tolist() == [0, 1]
    assert result["X"].shape == (2, 2)
    assert result["X"].toarray().tolist() == [
        [0.0, 1.0],
        [0.5, 0.5],
    ]


def test_prepare_feedback_training_data_rejects_unknown_books():
    aggregated = pd.DataFrame(
        {
            "book_id": ["UNKNOWN"],
            "label": [1],
            "sample_weight": [1.0],
        }
    )

    with pytest.raises(ValueError, match="unknown book IDs"):
        prepare_feedback_training_data(
            aggregated_feedback=aggregated,
            item_tfidf=csr_matrix([[1.0, 0.0]]),
            book_ids=np.array(["A"]),
        )


def test_prepare_feedback_training_data_handles_empty_feedback():
    aggregated = pd.DataFrame(
        columns=[
            "book_id",
            "label",
            "sample_weight",
        ]
    )

    result = prepare_feedback_training_data(
        aggregated_feedback=aggregated,
        item_tfidf=csr_matrix([[1.0, 0.0]]),
        book_ids=np.array(["A"]),
    )

    assert result["X"].shape == (0, 2)
    assert len(result["y"]) == 0
    assert result["book_ids"] == []


def test_train_feedback_classifier():

    training_data = {
        "X": csr_matrix(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        ),
        "y": np.array([1, 1, 0, 0]),
        "sample_weights": np.ones(4, dtype=np.float32),
    }

    model = train_feedback_classifier(training_data)

    assert model.classes_.tolist() == [0, 1]
    assert model.n_features_in_ == 2
    assert model.predict(training_data["X"]).tolist() == [1, 1, 0, 0]


def test_train_feedback_classifier_rejects_single_class():
    training_data = {
        "X": csr_matrix([[1.0, 0.0], [0.9, 0.1]]),
        "y": np.array([1, 1]),
        "sample_weights": np.ones(2),
    }

    with pytest.raises(ValueError, match="both positive and negative"):
        train_feedback_classifier(training_data)


def test_train_feedback_classifier_rejects_invalid_sample_weights():
    training_data = {
        "X": csr_matrix([[1.0, 0.0], [0.0, 1.0]]),
        "y": np.array([0, 1]),
        "sample_weights": np.array([1.0, 0.0]),
    }

    with pytest.raises(ValueError, match="finite and positive"):
        train_feedback_classifier(training_data)


def test_evaluate_feedback_classifier():
    X = csr_matrix(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2],
            [0.7, 0.3],
            [0.0, 1.0],
            [0.1, 0.9],
            [0.2, 0.8],
            [0.3, 0.7],
        ]
    )

    training_data = {
        "X": X,
        "y": np.array([1, 1, 1, 1, 0, 0, 0, 0]),
        "sample_weights": np.ones(8, dtype=np.float32),
    }

    result = evaluate_feedback_classifier(training_data)

    assert "metrics" in result
    assert "model" in result
    assert "train_indices" in result
    assert "test_indices" in result

    assert set(result["metrics"]) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "baseline_accuracy",
        "baseline_f1",
    }

    assert 0 <= result["metrics"]["roc_auc"] <= 1
    assert len(result["train_indices"]) == 6
    assert len(result["test_indices"]) == 2


def test_evaluate_feedback_classifier_rejects_single_class():
    training_data = {
        "X": csr_matrix(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.8, 0.2],
            ]
        ),
        "y": np.array([1, 1, 1]),
        "sample_weights": np.ones(3),
    }

    with pytest.raises(ValueError, match="both positive and negative"):
        evaluate_feedback_classifier(training_data)


def test_evaluate_feedback_classifier_rejects_insufficient_class_examples():
    training_data = {
        "X": csr_matrix(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        ),
        "y": np.array([1, 0, 0]),
        "sample_weights": np.ones(3),
    }

    with pytest.raises(ValueError, match="At least two books per class"):
        evaluate_feedback_classifier(training_data)


def test_fit_final_feedback_classifier():
    training_data = {
        "X": csr_matrix(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        ),
        "y": np.array([1, 1, 0, 0]),
        "sample_weights": np.ones(4),
    }

    model = fit_final_feedback_classifier(training_data)

    assert model.classes_.tolist() == [0, 1]


def test_score_catalogue():
    training_data = {
        "X": csr_matrix(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        ),
        "y": np.array([1, 1, 0, 0]),
        "sample_weights": np.ones(4),
    }

    model = fit_final_feedback_classifier(training_data)

    item_tfidf = csr_matrix(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.8, 0.2],
        ]
    )

    book_ids = np.array(["A", "B", "C"])

    result = score_catalogue(
        classifier=model,
        item_tfidf=item_tfidf,
        book_ids=book_ids,
    )

    assert len(result) == 3
    assert set(result.columns) == {
        "book_id",
        "preference_score",
    }
    assert result["preference_score"].between(0, 1).all()
    assert result["preference_score"].is_monotonic_decreasing
    assert result.iloc[0]["book_id"] == "A"
