import json

import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from bookloop.recommenders import HybridRecommender
from bookloop.training.manifest import create_artifact_manifest
from bookloop.training.serving_artifacts import export_serving_artifacts


@pytest.fixture
def candidate_dir(tmp_path):
    candidate = tmp_path / "candidate"
    candidate.mkdir()

    pd.DataFrame({"user_id": [1, 2]}).to_csv(candidate / "user_ids.csv", index=False)
    pd.DataFrame({"book_id": [101, 102, 103]}).to_csv(
        candidate / "book_ids.csv", index=False
    )

    pd.DataFrame(
        {
            "book_id": [101, 102, 103],
            "title": ["Book A", "Book B", "Book C"],
            "authors": ["Author A", "Author B", "Author C"],
        }
    ).to_csv(candidate / "books_metadata.csv", index=False)

    save_npz(
        candidate / "user_item_train.npz",
        csr_matrix(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
    )

    save_npz(
        candidate / "item_similarity.npz",
        csr_matrix(
            [
                [1.0, 0.2, 0.1],
                [0.2, 1.0, 0.3],
                [0.1, 0.3, 1.0],
            ]
        ),
    )

    save_npz(
        candidate / "item_tfidf.npz",
        csr_matrix(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.5],
            ]
        ),
    )

    config = {
        "validation_cf_weight": 0.2,
        "validation_content_weight": 0.8,
        "validation_feedback_weight": 0.0,
    }

    (candidate / "training_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    create_artifact_manifest(candidate)

    return candidate


def test_export_creates_valid_serving_artifacts(
    candidate_dir,
    tmp_path,
):
    serving_dir = tmp_path / "serving"

    result = export_serving_artifacts(candidate_dir, serving_dir)

    expected_files = {
        "user_to_idx.json",
        "book_to_idx.json",
        "user_item_matrix.npz",
        "item_similarity.npz",
        "content_profiles.npz",
        "book_tfidf_matrix.npz",
        "books_metadata.csv",
        "artifact_manifest.json",
    }

    assert expected_files == {path.name for path in serving_dir.iterdir()}

    assert result["manifest"]["valid"] is True
    assert result["n_users"] == 2
    assert result["n_books"] == 3
    assert result["n_features"] == 2

    assert result["weights"] == {
        "cf_weight": 0.2,
        "content_weight": 0.8,
        "feedback_weight": 0.0,
    }


def test_exported_artifacts_load_in_recommender(
    candidate_dir,
    tmp_path,
):
    serving_dir = tmp_path / "serving"

    export_serving_artifacts(candidate_dir, serving_dir)

    recommender = HybridRecommender(
        artifact_dir=serving_dir,
        cf_weight=0.2,
        content_weight=0.8,
    )

    assert recommender.user_item.shape == (2, 3)
    assert recommender.item_similarity.shape == (3, 3)
    assert recommender.book_tfidf.shape == (3, 2)
    assert recommender.content_profiles.shape == (2, 2)


def test_invalid_candidate_manifest_prevents_export(
    candidate_dir,
    tmp_path,
):
    (candidate_dir / "training_config.json").write_text("{}")

    with pytest.raises(
        ValueError,
        match="Candidate manifest verification failed",
    ):
        export_serving_artifacts(
            candidate_dir,
            tmp_path / "serving",
        )


def test_export_rejects_invalid_weights(
    candidate_dir,
    tmp_path,
):
    config_path = candidate_dir / "training_config.json"
    config = json.loads(config_path.read_text())
    config["validation_cf_weight"] = 0.5
    config_path.write_text(json.dumps(config))

    create_artifact_manifest(candidate_dir)

    with pytest.raises(ValueError, match="must sum to 1"):
        export_serving_artifacts(
            candidate_dir,
            tmp_path / "serving",
        )


def test_export_rejects_matrix_dimension_mismatch(
    candidate_dir,
    tmp_path,
):
    save_npz(
        candidate_dir / "user_item_train.npz",
        csr_matrix([[1.0, 0.0]]),
    )

    create_artifact_manifest(candidate_dir)

    with pytest.raises(ValueError, match="User-item matrix shape"):
        export_serving_artifacts(
            candidate_dir,
            tmp_path / "serving",
        )


def test_export_rejects_nonempty_serving_directory(
    candidate_dir,
    tmp_path,
):
    serving_dir = tmp_path / "serving"
    serving_dir.mkdir()
    (serving_dir / "existing.txt").write_text("keep me")

    with pytest.raises(FileExistsError):
        export_serving_artifacts(candidate_dir, serving_dir)

    assert (serving_dir / "existing.txt").read_text() == "keep me"
