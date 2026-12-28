import numpy as np
import pandas as pd

from bookloop.recommenders.evaluation import evaluate_recommendations
from bookloop.training.evaluation import ranking_metrics


DIVERSITY_METRICS = (
    "unique_author_ratio",
    "author_concentration",
    "intra_list_similarity",
    "popularity_novelty",
)


def _validate_recommendations(
    recommendations: dict[int, list[int]],
    book_count: int,
    top_k: int,
) -> dict[int, list[int]]:
    if not recommendations:
        raise ValueError("recommendations cannot be empty")

    validated = {}

    for user_id, indices in recommendations.items():
        if not isinstance(indices, (list, tuple, np.ndarray)):
            raise ValueError(
                f"recommendations for user {user_id} must be a sequence"
            )

        normalized = []

        for index in indices:
            if (
                isinstance(index, bool)
                or not isinstance(index, (int, np.integer))
                or index < 0
                or index >= book_count
            ):
                raise ValueError(
                    f"invalid book index for user {user_id}: {index}"
                )

            normalized.append(int(index))

        if len(normalized) != len(set(normalized)):
            raise ValueError(
                f"duplicate recommendations for user {user_id}"
            )

        validated[user_id] = normalized[:top_k]

    return validated


def _evaluate_diversity(
    recommendations: dict[int, list[int]],
    book_ids: list[int] | np.ndarray,
    catalogue: pd.DataFrame,
    item_tfidf,
) -> dict[str, float]:
    catalogue_by_id = catalogue.set_index("book_id")

    metric_values = {name: [] for name in DIVERSITY_METRICS}
    recommended_ids = set()
    recommendation_count = 0

    for indices in recommendations.values():
        ids = [str(book_ids[index]) for index in indices]
        recommended_ids.update(ids)
        recommendation_count += len(ids)

        user_recommendations = pd.DataFrame(
            {
                "book_id": ids,
            }
        )

        user_recommendations["authors"] = (
            user_recommendations["book_id"]
            .map(catalogue_by_id["authors"])
        )

        metrics = evaluate_recommendations(
            recommendations=user_recommendations,
            item_tfidf=item_tfidf,
            book_ids=book_ids,
            catalogue=catalogue,
        )

        for name in DIVERSITY_METRICS:
            metric_values[name].append(float(metrics[name]))

    results = {
        name: float(np.mean(values)) if values else 0.0
        for name, values in metric_values.items()
    }

    results["catalogue_coverage"] = (
        len(recommended_ids) / len(catalogue)
    )
    results["recommendation_count"] = recommendation_count

    return results


def evaluate_feedback_recommendations(
    baseline_recommendations: dict[int, list[int]],
    feedback_recommendations: dict[int, list[int]],
    relevant_by_user: dict[int, set[int]],
    book_ids: list[int] | np.ndarray,
    catalogue: pd.DataFrame,
    item_tfidf,
    top_k: int = 10,
) -> pd.DataFrame:
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    book_ids = np.asarray(book_ids)

    if len(book_ids) == 0 or len(set(map(str, book_ids))) != len(book_ids):
        raise ValueError("book_ids must be nonempty and unique")

    if item_tfidf.shape[0] != len(book_ids):
        raise ValueError("item_tfidf rows must match book_ids")

    required_columns = {"book_id", "authors", "ratings_count"}
    missing_columns = required_columns - set(catalogue.columns)

    if missing_columns:
        raise ValueError(
            f"catalogue missing required columns: {sorted(missing_columns)}"
        )

    catalogue = catalogue.copy()
    catalogue["book_id"] = catalogue["book_id"].astype(str)

    if catalogue["book_id"].duplicated().any():
        raise ValueError("catalogue book_ids must be unique")

    catalogue_ids = set(catalogue["book_id"])
    expected_ids = set(map(str, book_ids))

    if not expected_ids.issubset(catalogue_ids):
        raise ValueError("catalogue missing recommended books or catalogue entries")

    if not catalogue_ids.issubset(expected_ids):
        raise ValueError("catalogue contains unexpected book IDs")


    baseline = _validate_recommendations(
        baseline_recommendations,
        len(book_ids),
        top_k,
    )
    feedback = _validate_recommendations(
        feedback_recommendations,
        len(book_ids),
        top_k,
    )

    if set(baseline) != set(feedback):
        raise ValueError(
            "baseline and feedback recommendations must contain the same users"
        )

    if set(baseline) != set(relevant_by_user):
        raise ValueError(
            "recommendations and relevant_by_user must contain the same users"
        )

    rows = {}

    for name, recommendations in (
        ("baseline", baseline),
        ("feedback", feedback),
    ):
        ranking = ranking_metrics(
            recommendations,
            relevant_by_user,
            book_ids,
            top_k,
        )

        diversity = _evaluate_diversity(
            recommendations=recommendations,
            book_ids=book_ids,
            catalogue=catalogue,
            item_tfidf=item_tfidf,
        )

        rows[name] = {
            **ranking,
            **diversity,
        }

    return pd.DataFrame.from_dict(rows, orient="index")