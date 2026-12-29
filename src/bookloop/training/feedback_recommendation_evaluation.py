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


def split_user_feedback(
    feedback_events: list[dict],
    train_fraction: float = 0.8,
    min_train_events: int = 3,
) -> dict[int, tuple[list[dict], list[dict]]]:
    """Split each user's preference feedback chronologically."""

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")

    if (
        not isinstance(min_train_events, int)
        or isinstance(min_train_events, bool)
        or min_train_events < 1
    ):
        raise ValueError("min_train_events must be a positive integer.")

    grouped = {}

    for event in feedback_events:
        if event.get("feedback_type") not in {
            "like",
            "dislike",
            "not_interested",
        }:
            continue

        user_id = event.get("user_id")
        if user_id is None:
            continue

        grouped.setdefault(int(user_id), []).append(event)

    splits = {}

    for user_id, events in grouped.items():
        events = sorted(
            events,
            key=lambda event: (
                event.get("created_at", ""),
                event.get("event_id", ""),
            ),
        )

        split_index = int(len(events) * train_fraction)

        if split_index < min_train_events:
            continue

        if split_index >= len(events):
            continue

        train_events = events[:split_index]
        held_out_events = events[split_index:]

        if not any(
            event["feedback_type"] == "like"
            for event in held_out_events
        ):
            continue

        splits[user_id] = (train_events, held_out_events)

    return splits


def evaluate_individual_feedback_recommendations(
    recommender,
    feedback_events: list[dict],
    catalogue: pd.DataFrame,
    top_k: int = 10,
    train_fraction: float = 0.8,
    min_train_events: int = 3,
    exclude_book_ids_by_user: dict[int, set[str]] | None = None,
) -> pd.DataFrame:
    """Compare baseline and individually personalized recommendations."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    book_ids = np.asarray([
        recommender.idx_to_book[index]
        for index in range(len(recommender.idx_to_book))
    ])

    splits = split_user_feedback(
        feedback_events,
        train_fraction=train_fraction,
        min_train_events=min_train_events,
    )

    if not splits:
        raise ValueError("No users have sufficient feedback for evaluation")

    baseline_recommendations = {}
    personalized_recommendations = {}
    relevant_by_user = {}
    negative_by_user = {}

    for user_id, (train_events, held_out_events) in splits.items():
        user_key = str(user_id)

        if user_key not in recommender.user_to_idx:
            continue

        user_idx = recommender.user_to_idx[user_key]

        seen_indices = recommender.user_item[user_idx].indices
        seen_book_ids = {
            str(recommender.idx_to_book[int(index)])
            for index in seen_indices
        }

        excluded = set(
            (exclude_book_ids_by_user or {}).get(user_id, set())
        )
        excluded.update(seen_book_ids)

        # Only evaluate books the recommender can actually recommend.
        relevant = {
            str(event["book_id"])
            for event in held_out_events
            if event["feedback_type"] == "like"
            and str(event["book_id"]) in recommender.book_to_idx
            and str(event["book_id"]) not in excluded
        }

        negative = {
            str(event["book_id"])
            for event in held_out_events
            if event["feedback_type"] in {
                "dislike",
                "not_interested",
            }
            and str(event["book_id"]) in recommender.book_to_idx
            and str(event["book_id"]) not in excluded
        }

        if not relevant:
            continue

        baseline = recommender.recommend(
            user_id=user_id,
            top_n=top_k,
            exclude_book_ids=excluded,
            feedback_events=[],
        )

        personalized = recommender.recommend(
            user_id=user_id,
            top_n=top_k,
            exclude_book_ids=excluded,
            feedback_events=train_events,
        )

        baseline_ids = baseline["id"].astype(str).tolist()
        personalized_ids = personalized["id"].astype(str).tolist()

        baseline_recommendations[user_id] = [
            recommender.book_to_idx[book_id]
            for book_id in baseline_ids
        ]

        personalized_recommendations[user_id] = [
            recommender.book_to_idx[book_id]
            for book_id in personalized_ids
        ]

        relevant_by_user[user_id] = {
            int(book_id) for book_id in relevant
        }

        negative_by_user[user_id] = negative

    if not baseline_recommendations:
        raise ValueError(
            "No eligible users or held-out relevant books for evaluation"
        )

    results = evaluate_feedback_recommendations(
        baseline_recommendations=baseline_recommendations,
        feedback_recommendations=personalized_recommendations,
        relevant_by_user=relevant_by_user,
        book_ids=book_ids,
        catalogue=catalogue,
        item_tfidf=recommender.book_tfidf,
        top_k=top_k,
    )

    for name, recommendations in (
        ("baseline", baseline_recommendations),
        ("feedback", personalized_recommendations),
    ):
        exposures = []

        for user_id, indices in recommendations.items():
            recommended_ids = {
                str(book_ids[index])
                for index in indices
            }

            negative_ids = negative_by_user[user_id]

            exposures.append(
                len(recommended_ids & negative_ids)
                / len(recommended_ids)
                if recommended_ids
                else 0.0
            )

        results.loc[name, "negative_feedback_exposure"] = (
            float(np.mean(exposures)) if exposures else 0.0
        )

    return results
