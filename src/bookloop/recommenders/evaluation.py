"""Evaluation metrics for personalised recommendation lists."""

import numpy as np
import pandas as pd


def unique_author_ratio(recommendations: pd.DataFrame) -> float:
    """Return the ratio of unique credited authors to recommended books."""
    if recommendations.empty:
        return 0.0

    authors = {
        author.strip().casefold()
        for value in recommendations["authors"].dropna()
        for author in str(value).split(",")
        if author.strip()
    }

    return len(authors) / len(recommendations)


def author_concentration(recommendations: pd.DataFrame) -> float:
    """Calculate author concentration using the Herfindahl-Hirschman Index."""
    if recommendations.empty:
        return 0.0

    author_counts = {}

    for value in recommendations["authors"].dropna():
        authors = {
            author.strip().casefold()
            for author in str(value).split(",")
            if author.strip()
        }

        if not authors:
            continue

        contribution = 1.0 / len(authors)

        for author in authors:
            author_counts[author] = (
                author_counts.get(author, 0.0) + contribution
            )

    total = sum(author_counts.values())

    if total == 0:
        return 0.0

    shares = np.array(
        list(author_counts.values()),
        dtype=np.float64,
    ) / total

    return float(np.sum(shares ** 2))

def intra_list_similarity(
    recommendations: pd.DataFrame,
    item_tfidf,
    book_ids: list[str],
) -> float:
    """Calculate mean pairwise cosine similarity between recommendations."""
    if len(recommendations) < 2:
        return 0.0

    book_to_index = {
        str(book_id): index
        for index, book_id in enumerate(book_ids)
    }

    recommended_ids = recommendations["book_id"].astype(str).tolist()

    missing_ids = set(recommended_ids) - set(book_to_index)
    if missing_ids:
        raise ValueError(f"Unknown book IDs: {sorted(missing_ids)}")

    indices = [book_to_index[book_id] for book_id in recommended_ids]
    vectors = item_tfidf[indices]

    similarities = (vectors @ vectors.T).toarray()
    upper_triangle = similarities[
        np.triu_indices(len(indices), k=1)
    ]

    return float(np.mean(upper_triangle))


def popularity_novelty(
    recommendations: pd.DataFrame,
    catalogue: pd.DataFrame,
) -> float:
    """Calculate mean self-information from catalogue rating counts."""
    if recommendations.empty:
        return 0.0

    total_ratings = catalogue["ratings_count"].sum()

    if total_ratings <= 0:
        return 0.0

    popularity = catalogue.set_index("book_id")["ratings_count"]
    recommended_ids = recommendations["book_id"].astype(str)

    counts = popularity.reindex(recommended_ids).fillna(0).to_numpy(
        dtype=np.float64
    )

    probabilities = np.maximum(
        counts / total_ratings,
        1.0 / total_ratings,
    )

    return float(np.mean(-np.log2(probabilities)))


def evaluate_recommendations(
    recommendations: pd.DataFrame,
    item_tfidf,
    book_ids: list[str],
    catalogue: pd.DataFrame,
) -> dict[str, float]:
    """Evaluate a recommendation list using multiple quality metrics."""
    return {
        "unique_author_ratio": unique_author_ratio(recommendations),
        "author_concentration": author_concentration(recommendations),
        "intra_list_similarity": intra_list_similarity(
            recommendations,
            item_tfidf,
            book_ids,
        ),
        "popularity_novelty": popularity_novelty(
            recommendations,
            catalogue,
        ),
    }