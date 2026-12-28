import numpy as np
import pandas as pd
import pytest
from scipy.sparse import save_npz, csr_matrix

from bookloop.recommenders.goodbooks_v2 import GoodbooksV2Recommender


@pytest.fixture
def artifact_dir(tmp_path):
    """Create a small, internally consistent Goodbooks v2 artifact set."""

    artifact_dir = tmp_path / "goodbooks_v2"
    artifact_dir.mkdir()

    # Matrix rows correspond to book IDs [101, 102, 103].
    # Columns correspond to features [fantasy, mystery].
    matrix = csr_matrix(
        np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.8, 0.2],
            ],
            dtype=np.float32,
        )
    )

    save_npz(artifact_dir / "item_tfidf.npz", matrix)

    pd.DataFrame(
        {"book_id": [101, 102, 103]}
    ).to_csv(artifact_dir / "book_ids.csv", index=False)

    pd.DataFrame(
        {
            "feature_index": [0, 1],
            "feature_name": ["fantasy", "mystery"],
        }
    ).to_csv(artifact_dir / "content_features.csv", index=False)

    # Deliberately use a different order to verify metadata alignment.
    pd.DataFrame(
        {
            "book_id": [103, 101, 102],
            "title": ["Book C", "Book A", "Book B"],
            "authors": ["Author C", "Author A", "Author B"],
            "ratings_count": [300, 100, 200],
        }
    ).to_csv(artifact_dir / "books_metadata.csv", index=False)

    return artifact_dir


def test_loads_and_aligns_candidate_artifacts(artifact_dir):
    recommender = GoodbooksV2Recommender(artifact_dir)

    assert recommender.item_tfidf.shape == (3, 2)
    assert recommender.book_ids == ["101", "102", "103"]
    assert recommender.feature_names == ["fantasy", "mystery"]

    assert recommender.books["book_id"].tolist() == [
        "101",
        "102",
        "103",
    ]

    assert recommender.books["title"].tolist() == [
        "Book A",
        "Book B",
        "Book C",
    ]


def test_recommends_books_matching_preferences(artifact_dir):
    recommender = GoodbooksV2Recommender(artifact_dir)

    recommendations = recommender.recommend(
        preferences=["fantasy"],
        top_n=2,
    )

    assert recommendations["book_id"].tolist() == [
        "101",
        "103",
    ]

    assert recommendations["title"].tolist() == [
        "Book A",
        "Book C",
    ]

    assert recommendations["score"].iloc[0] >= (
        recommendations["score"].iloc[1]
    )


def test_missing_artifact_is_rejected(artifact_dir):
    (artifact_dir / "book_ids.csv").unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Missing Goodbooks v2 artifacts",
    ):
        GoodbooksV2Recommender(artifact_dir)


def test_incorrect_matrix_shape_is_rejected(artifact_dir):
    save_npz(
        artifact_dir / "item_tfidf.npz",
        csr_matrix(np.ones((3, 3), dtype=np.float32)),
    )

    with pytest.raises(
        ValueError,
        match="does not match expected shape",
    ):
        GoodbooksV2Recommender(artifact_dir)

def test_duplicate_book_ids_are_rejected(artifact_dir):
    pd.DataFrame(
        {
            "book_id": [101, 101, 103],
            "title": ["Book A", "Duplicate A", "Book C"],
            "authors": ["Author A", "Author A", "Author C"],
            "ratings_count": [100, 150, 300],
        }
    ).to_csv(artifact_dir / "books_metadata.csv", index=False)

    with pytest.raises(
        ValueError,
        match="Book metadata contains duplicate book IDs",
    ):
        GoodbooksV2Recommender(artifact_dir)
def test_missing_metadata_book_is_rejected(artifact_dir):
    pd.DataFrame(
        {
            "book_id": [101, 102],
            "title": ["Book A", "Book B"],
            "authors": ["Author A", "Author B"],
            "ratings_count": [100, 200],
        }
    ).to_csv(artifact_dir / "books_metadata.csv", index=False)

    with pytest.raises(
        ValueError,
        match="matrix books are missing metadata",
    ):
        GoodbooksV2Recommender(artifact_dir)


def test_non_contiguous_feature_indices_are_rejected(artifact_dir):
    pd.DataFrame(
        {
            "feature_index": [0, 2],
            "feature_name": ["fantasy", "mystery"],
        }
    ).to_csv(artifact_dir / "content_features.csv", index=False)

    with pytest.raises(
        ValueError,
        match="Feature indices are not contiguous",
    ):
        GoodbooksV2Recommender(artifact_dir)


def test_duplicate_feature_names_are_rejected(artifact_dir):
    pd.DataFrame(
        {
            "feature_index": [0, 1],
            "feature_name": ["fantasy", "fantasy"],
        }
    ).to_csv(artifact_dir / "content_features.csv", index=False)

    with pytest.raises(
        ValueError,
        match="Feature names are not unique",
    ):
        GoodbooksV2Recommender(artifact_dir)


def test_unknown_preferences_are_rejected(artifact_dir):
    recommender = GoodbooksV2Recommender(artifact_dir)

    with pytest.raises(
        ValueError,
        match="Unknown preference features",
    ):
        recommender.recommend(["science-fiction"])


def test_empty_preferences_are_rejected(artifact_dir):
    recommender = GoodbooksV2Recommender(artifact_dir)

    with pytest.raises(
        ValueError,
        match="At least one preference is required",
    ):
        recommender.recommend([])


def test_invalid_top_n_is_rejected(artifact_dir):
    recommender = GoodbooksV2Recommender(artifact_dir)

    with pytest.raises(
        ValueError,
        match="top_n must be between 1 and 100",
    ):
        recommender.recommend(["fantasy"], top_n=0)


def test_no_matching_books_is_rejected(artifact_dir):
    recommender = GoodbooksV2Recommender(artifact_dir)

    recommender.item_tfidf = csr_matrix(
        np.zeros((3, 2), dtype=np.float32)
    )

    with pytest.raises(
        ValueError,
        match="No books matched",
    ):
        recommender.recommend(["fantasy"])
