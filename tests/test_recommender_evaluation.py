import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from bookloop.recommenders.evaluation import (
    author_concentration,
    evaluate_recommendations,
    intra_list_similarity,
    popularity_novelty,
    unique_author_ratio,
)


def test_unique_author_ratio():
    recommendations = pd.DataFrame(
        {
            "book_id": ["1", "2", "3"],
            "authors": ["Author A", "Author B", "Author A"],
        }
    )

    assert unique_author_ratio(recommendations) == pytest.approx(2 / 3)


def test_author_concentration():
    recommendations = pd.DataFrame(
        {
            "book_id": ["1", "2", "3"],
            "authors": ["Author A", "Author A", "Author B"],
        }
    )

    # Shares: Author A = 2/3, Author B = 1/3.
    assert author_concentration(recommendations) == pytest.approx(5 / 9)


def test_intra_list_similarity():
    recommendations = pd.DataFrame(
        {
            "book_id": ["1", "2", "3"],
        }
    )

    # Book 1 and 2 are identical; book 3 is orthogonal.
    item_tfidf = csr_matrix(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    book_ids = ["1", "2", "3"]

    assert intra_list_similarity(
        recommendations,
        item_tfidf,
        book_ids,
    ) == pytest.approx(1 / 3)


def test_popularity_novelty():
    recommendations = pd.DataFrame(
        {
            "book_id": ["1", "2"],
        }
    )
    catalogue = pd.DataFrame(
        {
            "book_id": ["1", "2"],
            "ratings_count": [75, 25],
        }
    )

    # Probabilities are 0.75 and 0.25.
    expected = (-np.log2(0.75) - np.log2(0.25)) / 2

    assert popularity_novelty(
        recommendations,
        catalogue,
    ) == pytest.approx(expected)


def test_empty_recommendations():
    recommendations = pd.DataFrame(
        {
            "book_id": pd.Series(dtype=str),
            "authors": pd.Series(dtype=str),
        }
    )
    catalogue = pd.DataFrame(
        {
            "book_id": ["1"],
            "ratings_count": [100],
        }
    )

    assert unique_author_ratio(recommendations) == 0.0
    assert author_concentration(recommendations) == 0.0
    assert (
        intra_list_similarity(
            recommendations,
            csr_matrix([[1.0, 0.0]]),
            ["1"],
        )
        == 0.0
    )
    assert popularity_novelty(recommendations, catalogue) == 0.0


def test_evaluate_recommendations():
    recommendations = pd.DataFrame(
        {
            "book_id": ["1", "2", "3"],
            "authors": ["Author A", "Author B", "Author A"],
        }
    )

    item_tfidf = csr_matrix(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )

    book_ids = ["1", "2", "3"]

    catalogue = pd.DataFrame(
        {
            "book_id": ["1", "2", "3"],
            "ratings_count": [75, 25, 0],
        }
    )

    result = evaluate_recommendations(
        recommendations,
        item_tfidf,
        book_ids,
        catalogue,
    )

    assert set(result) == {
        "unique_author_ratio",
        "author_concentration",
        "intra_list_similarity",
        "popularity_novelty",
    }

    assert result["unique_author_ratio"] == pytest.approx(2 / 3)
    assert result["author_concentration"] == pytest.approx(5 / 9)
    assert result["intra_list_similarity"] == pytest.approx(1 / 3)
    assert all(np.isfinite(value) for value in result.values())
