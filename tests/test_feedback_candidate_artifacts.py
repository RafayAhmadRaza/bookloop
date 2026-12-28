
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from bookloop.training.feedback_model import (
    save_feedback_classifier_candidate,
)


@pytest.fixture
def candidate_data():
    return {
        "classifier": LogisticRegression(),
        "catalogue_scores": pd.DataFrame(
            {
                "book_id": [1, 2, 3],
                "preference_score": [0.9, 0.6, 0.2],
            }
        ),
        "metrics": {
            "accuracy": 0.8,
            "f1": 0.75,
            "roc_auc": 0.85,
            "baseline_f1": 0.5,
        },
        "acceptance": {
            "accepted": True,
            "roc_auc": 0.85,
            "f1": 0.75,
            "baseline_f1": 0.5,
            "positive_test_books": 4,
            "negative_test_books": 4,
            "reasons": [],
        },
        "aggregated_feedback": pd.DataFrame(
            {
                "book_id": [1, 2, 3],
                "feedback_count": [3, 2, 4],
                "mean_preference": [1.0, -1.0, 0.5],
                "label": [1, 0, 1],
                "sample_weight": [1.0, 1.0, 0.5],
            }
        ),
        "event_ids": ["event-1", "event-2", "event-3"],
    }


def save_candidate(tmp_path, candidate_data, candidate_dir=None):
    if candidate_dir is None:
        candidate_dir = tmp_path / "feedback_classifier"

    return save_feedback_classifier_candidate(
        candidate_dir=str(candidate_dir),
        **candidate_data,
    )


def test_save_feedback_classifier_candidate(tmp_path, candidate_data):
    result = save_candidate(tmp_path, candidate_data)

    candidate_dir = tmp_path / "feedback_classifier"

    assert result["candidate_dir"] == str(candidate_dir)
    assert all(result["checks"].values())

    assert (candidate_dir / "feedback_classifier.joblib").is_file()
    assert (
        candidate_dir / "catalogue_preference_scores.csv"
    ).is_file()
    assert (candidate_dir / "aggregated_feedback.csv").is_file()
    assert (candidate_dir / "metadata.json").is_file()

    metadata = json.loads(
        (candidate_dir / "metadata.json").read_text()
    )

    assert metadata["model_type"] == "logistic_regression"
    assert metadata["training_books"] == 3
    assert metadata["catalogue_books_scored"] == 3
    assert metadata["feedback_events"] == 3
    assert metadata["event_ids"] == candidate_data["event_ids"]
    assert metadata["acceptance"]["accepted"] is True


def test_rejected_candidate_is_not_saved(tmp_path, candidate_data):
    candidate_data["acceptance"]["accepted"] = False

    candidate_dir = tmp_path / "rejected_candidate"

    with pytest.raises(
        ValueError,
        match="Cannot save a rejected",
    ):
        save_candidate(
            tmp_path,
            candidate_data,
            candidate_dir,
        )

    assert not candidate_dir.exists()


def test_production_path_is_rejected_before_writing(
    tmp_path,
    candidate_data,
):
    candidate_dir = tmp_path / "artifacts" / "production" / "feedback"

    with pytest.raises(
        ValueError,
        match="cannot be saved to production",
    ):
        save_candidate(
            tmp_path,
            candidate_data,
            candidate_dir,
        )

    assert not candidate_dir.exists()


def test_duplicate_catalogue_book_ids_are_rejected(
    tmp_path,
    candidate_data,
):
    candidate_data["catalogue_scores"] = pd.DataFrame(
        {
            "book_id": [1, 1, 2],
            "preference_score": [0.9, 0.8, 0.2],
        }
    )

    candidate_dir = tmp_path / "duplicate_candidate"

    with pytest.raises(
        ValueError,
        match="duplicate book IDs",
    ):
        save_candidate(
            tmp_path,
            candidate_data,
            candidate_dir,
        )

    assert not (candidate_dir / "feedback_classifier.joblib").exists()


@pytest.mark.parametrize(
    "invalid_score",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_catalogue_scores_are_rejected(
    tmp_path,
    candidate_data,
    invalid_score,
):
    candidate_data["catalogue_scores"].loc[
        0,
        "preference_score",
    ] = invalid_score

    candidate_dir = tmp_path / "invalid_scores"

    with pytest.raises(
        ValueError,
        match="non-finite values",
    ):
        save_candidate(
            tmp_path,
            candidate_data,
            candidate_dir,
        )

    assert not (candidate_dir / "feedback_classifier.joblib").exists()


def test_missing_catalogue_columns_are_rejected(
    tmp_path,
    candidate_data,
):
    candidate_data["catalogue_scores"] = pd.DataFrame(
        {
            "book_id": [1, 2],
            "score": [0.9, 0.2],
        }
    )

    with pytest.raises(
        ValueError,
        match="missing required columns",
    ):
        save_candidate(tmp_path, candidate_data)
