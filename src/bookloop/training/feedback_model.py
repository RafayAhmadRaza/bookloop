import json
import joblib
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix

from sklearn.linear_model import LogisticRegression


from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def evaluate_feedback_classifier(
    training_data: dict,
    random_state: int = 42,
    test_size: float = 0.2,
) -> dict:
    """Evaluate feedback classifier against a majority-class baseline."""

    X = training_data["X"]
    y = training_data["y"]
    sample_weights = training_data["sample_weights"]

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Evaluation requires both positive and negative books."
        )

    class_counts = np.bincount(y, minlength=2)

    if class_counts.min() < 2:
        raise ValueError(
            "At least two books per class are required."
        )

    indices = np.arange(len(y))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = train_feedback_classifier(
        {
            "X": X[train_idx],
            "y": y[train_idx],
            "sample_weights": sample_weights[train_idx],
        },
        random_state=random_state,
    )

    y_true = y[test_idx]
    predictions = model.predict(X[test_idx])
    probabilities = model.predict_proba(X[test_idx])[:, 1]

    majority_class = int(np.bincount(y[train_idx]).argmax())
    baseline_predictions = np.full_like(y_true, majority_class)

    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "baseline_accuracy": accuracy_score(
            y_true, baseline_predictions
        ),
        "baseline_f1": f1_score(
            y_true, baseline_predictions, zero_division=0
        ),
    }

    return {
        "metrics": metrics,
        "model": model,
        "train_indices": train_idx,
        "test_indices": test_idx,
    }


def train_feedback_classifier(
    training_data: dict,
    random_state: int = 42,
) -> LogisticRegression:
    """Train a book-level preference classifier."""

    X = training_data["X"]
    y = training_data["y"]
    sample_weights = training_data["sample_weights"]

    if X.shape[0] < 2:
        raise ValueError(
            "At least two feedback books are required."
        )

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Feedback training requires both positive and negative books."
        )

    if len(sample_weights) != len(y):
        raise ValueError(
            "Sample weights and labels have different lengths."
        )

    if not np.isfinite(sample_weights).all() or (sample_weights <= 0).any():
        raise ValueError("Sample weights must be finite and positive.")

    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )

    classifier.fit(
        X,
        y,
        sample_weight=sample_weights,
    )

    return classifier

def aggregate_book_feedback(
    feedback: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate preference events into book-level training labels."""

    required_columns = {"book_id", "preference"}
    missing = required_columns - set(feedback.columns)

    if missing:
        raise ValueError(
            f"Feedback is missing columns: {sorted(missing)}"
        )

    if feedback.empty:
        return pd.DataFrame(
            columns=[
                "book_id",
                "feedback_count",
                "mean_preference",
                "label",
                "sample_weight",
            ]
        )

    if not feedback["preference"].isin([-1, 1]).all():
        raise ValueError("Preferences must be either -1 or 1.")

    aggregated = (
        feedback
        .groupby("book_id", as_index=False)
        .agg(
            feedback_count=("preference", "count"),
            mean_preference=("preference", "mean"),
        )
    )

    # Conflicting feedback with an exact zero mean is excluded.
    aggregated = aggregated.loc[
        aggregated["mean_preference"] != 0
    ].copy()

    aggregated["label"] = (
        aggregated["mean_preference"] > 0
    ).astype("int8")

    aggregated["sample_weight"] = (
        aggregated["mean_preference"].abs()
    )

    return aggregated.reset_index(drop=True)

def prepare_feedback_training_data(
    aggregated_feedback: pd.DataFrame,
    item_tfidf: csr_matrix,
    book_ids: np.ndarray,
) -> dict:
    """Map aggregated feedback labels to the existing TF-IDF matrix."""

    if item_tfidf.shape[0] != len(book_ids):
        raise ValueError(
            "TF-IDF rows and book IDs have different lengths."
        )

    normlaized_book_ids=[
        str(book_id).strip()
        for book_id in book_ids
    ]

    if len(set(normlaized_book_ids)) != len(normlaized_book_ids):
        raise ValueError("Book IDs must be unique.")

    book_to_idx = {
        book_id: index
        for index, book_id in enumerate(normlaized_book_ids)
    }

    if aggregated_feedback.empty:
        return {
            "X": item_tfidf[:0].copy(),
            "y": np.array([], dtype=np.int8),
            "sample_weights": np.array([], dtype=np.float32),
            "book_ids": [],
        }

    feedback = aggregated_feedback.copy()
    feedback["book_id"] = feedback["book_id"].astype(str).str.strip()

    unknown_books = set(feedback["book_id"]) - set(book_to_idx)

    if unknown_books:
        raise ValueError(
            f"Feedback contains unknown book IDs: {len(unknown_books)}"
        )

    indices = feedback["book_id"].map(book_to_idx).to_numpy(
        dtype=np.int32
    )

    X = item_tfidf[indices].tocsr()

    return {
        "X": X,
        "y": feedback["label"].to_numpy(dtype=np.int8),
        "sample_weights": feedback["sample_weight"].to_numpy(
            dtype=np.float32
        ),
        "book_ids": feedback["book_id"].tolist(),
    }

def fit_final_feedback_classifier(
    training_data: dict,
    random_state: int = 42,
) -> LogisticRegression:
    """Fit the final classifier using all eligible feedback."""

    return train_feedback_classifier(
        training_data=training_data,
        random_state=random_state,
    )
def score_catalogue(
    classifier: LogisticRegression,
    item_tfidf: csr_matrix,
    book_ids: np.ndarray,
) -> pd.DataFrame:
    """Score every catalogue book by predicted positive preference."""

    if item_tfidf.shape[0] != len(book_ids):
        raise ValueError(
            "TF-IDF rows and book IDs have different lengths."
        )

    if len(set(book_ids)) != len(book_ids):
        raise ValueError("Book IDs must be unique.")

    probabilities = classifier.predict_proba(item_tfidf)[:, 1]

    return pd.DataFrame({
        "book_id": book_ids,
        "preference_score": probabilities,
    }).sort_values(
        "preference_score",
        ascending=False,
    ).reset_index(drop=True)


def assess_feedback_classifier_candidate(
    metrics: dict,
    test_labels: np.ndarray,
) -> dict:
    """Decide whether the feedback classifier beats its baseline."""

    required_metrics = {
        "roc_auc",
        "f1",
        "baseline_f1",
    }

    missing = required_metrics - metrics.keys()

    if missing:
        raise ValueError(
            f"Missing evaluation metrics: {sorted(missing)}"
        )

    test_labels = np.asarray(test_labels)

    if not set(np.unique(test_labels)).issubset({0, 1}):
        raise ValueError("Test labels must contain only 0 and 1.")

    positive_count = int((test_labels == 1).sum())
    negative_count = int((test_labels == 0).sum())

    reasons = []

    if positive_count == 0 or negative_count == 0:
        reasons.append(
            "Evaluation set must contain both preference classes."
        )

    if metrics["roc_auc"] <= 0.5:
        reasons.append("ROC-AUC must be greater than 0.5.")

    if metrics["f1"] <= metrics["baseline_f1"]:
        reasons.append(
            "Classifier F1 must exceed majority-baseline F1."
        )

    return {
        "accepted": not reasons,
        "roc_auc": float(metrics["roc_auc"]),
        "f1": float(metrics["f1"]),
        "baseline_f1": float(metrics["baseline_f1"]),
        "positive_test_books": positive_count,
        "negative_test_books": negative_count,
        "reasons": reasons,
    }


def save_feedback_classifier_candidate(
    candidate_dir: str,
    classifier,
    catalogue_scores: pd.DataFrame,
    metrics: dict,
    acceptance: dict,
    aggregated_feedback: pd.DataFrame,
    event_ids: list[str],
) -> dict:
        """Save an accepted feedback classifier and its evaluation metadata."""

        candidate_dir = Path(candidate_dir)

        # Reject production paths before creating or writing anything.
        if "production" in candidate_dir.parts:
            raise ValueError(
                "Feedback candidates cannot be saved to production."
            )

        if not acceptance["accepted"]:
            raise ValueError(
                "Cannot save a rejected feedback classifier candidate."
            )

        candidate_dir.mkdir(parents=True, exist_ok=True)
        
        required_columns = {"book_id", "preference_score"}

        if not required_columns.issubset(catalogue_scores.columns):
            raise ValueError("Catalogue scores are missing required columns.")

        if catalogue_scores["book_id"].duplicated().any():
            raise ValueError("Catalogue scores contain duplicate book IDs.")

        if not np.isfinite(
            catalogue_scores["preference_score"].to_numpy(dtype=float)
        ).all():
            raise ValueError("Catalogue scores contain non-finite values.")

        joblib.dump(
            classifier,
            candidate_dir / "feedback_classifier.joblib",
        )

        catalogue_scores.to_csv(
            candidate_dir / "catalogue_preference_scores.csv",
            index=False,
        )

        aggregated_feedback.to_csv(
            candidate_dir / "aggregated_feedback.csv",
            index=False,
        )

        metadata = {
            "model_type": "logistic_regression",
            "training_method": "book_metadata_tfidf_feedback_classifier",
            "training_books": int(len(aggregated_feedback)),
            "catalogue_books_scored": int(len(catalogue_scores)),
            "feedback_events": int(len(event_ids)),
            "evaluation_metrics": {
                key: float(value)
                for key, value in metrics.items()
            },
            "acceptance": acceptance,
            "event_ids": event_ids,
        }

        (candidate_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )

        checks = {
            "classifier_saved": (
                (candidate_dir / "feedback_classifier.joblib").is_file()
            ),
            "catalogue_scores_saved": (
                (candidate_dir / "catalogue_preference_scores.csv").is_file()
            ),
            "metadata_saved": (
                (candidate_dir / "metadata.json").is_file()
            ),
            "candidate_not_production": (
                "production" not in candidate_dir.parts
            ),
            "acceptance_passed": acceptance["accepted"],
        }

        if not all(checks.values()):
            raise RuntimeError(
                f"Feedback candidate integrity checks failed: {checks}"
            )

        print("\nFeedback classifier candidate saved:")
        print(candidate_dir)

        return {
            "candidate_dir": str(candidate_dir),
            "metadata": metadata,
            "checks": checks,
        }

