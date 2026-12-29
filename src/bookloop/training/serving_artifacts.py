
import json
from pathlib import Path

import pandas as pd
from scipy.sparse import load_npz, save_npz

from bookloop.training.manifest import (
    create_artifact_manifest,
    verify_artifact_manifest,
)


def export_serving_artifacts(
    candidate_dir: str | Path,
    serving_dir: str | Path,
) -> dict:
    """Convert a validated training candidate into serving artifacts."""

    candidate_dir = Path(candidate_dir)
    serving_dir = Path(serving_dir)

    if serving_dir.exists() and any(serving_dir.iterdir()):
        raise FileExistsError(
            f"Serving directory is not empty: {serving_dir}"
        )

    candidate_manifest = verify_artifact_manifest(candidate_dir)

    if not candidate_manifest["valid"]:
        raise ValueError(
            f"Candidate manifest verification failed: {candidate_manifest}"
        )

    config_path = candidate_dir / "training_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    cf_weight = config.get("validation_cf_weight")
    content_weight = config.get("validation_content_weight")
    feedback_weight = config.get("validation_feedback_weight")

    if cf_weight is None or content_weight is None:
        raise ValueError("Candidate is missing selected hybrid weights.")

    if feedback_weight is None:
        raise ValueError("Candidate is missing its selected feedback weight.")

    if not 0 <= cf_weight <= 1 or not 0 <= content_weight <= 1:
        raise ValueError("Candidate contains invalid hybrid weights.")

    if abs(cf_weight + content_weight - 1.0) > 1e-9:
        raise ValueError("Candidate hybrid weights must sum to 1.")

    if not 0 <= feedback_weight < 1:
        raise ValueError("Candidate contains an invalid feedback weight.")

    user_ids = (
        pd.read_csv(candidate_dir / "user_ids.csv")["user_id"]
        .astype(str)
    )
    book_ids = (
        pd.read_csv(candidate_dir / "book_ids.csv")["book_id"]
        .astype(str)
    )

    if user_ids.duplicated().any():
        raise ValueError("Candidate contains duplicate user IDs.")

    if book_ids.duplicated().any():
        raise ValueError("Candidate contains duplicate book IDs.")

    user_to_idx = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }
    book_to_idx = {
        book_id: index
        for index, book_id in enumerate(book_ids)
    }

    user_item = load_npz(candidate_dir / "user_item_train.npz")
    item_similarity = load_npz(candidate_dir / "item_similarity.npz")
    book_tfidf = load_npz(candidate_dir / "item_tfidf.npz")

    expected_user_item_shape = (len(user_ids), len(book_ids))

    if user_item.shape != expected_user_item_shape:
        raise ValueError(
            f"User-item matrix shape {user_item.shape} does not match "
            f"expected {expected_user_item_shape}."
        )

    if item_similarity.shape != (len(book_ids), len(book_ids)):
        raise ValueError("Item similarity matrix shape is invalid.")

    if book_tfidf.shape[0] != len(book_ids):
        raise ValueError("TF-IDF rows do not match candidate book ordering.")

    content_profiles = user_item @ book_tfidf

    books = pd.read_csv(candidate_dir / "books_metadata.csv")

    required_columns = {"book_id"}
    if not required_columns.issubset(books.columns):
        raise ValueError("Candidate metadata is missing book_id.")

    books = books.rename(columns={"book_id": "id"})
    books["id"] = books["id"].astype(str)

    if books["id"].duplicated().any():
        raise ValueError("Candidate metadata contains duplicate book IDs.")

    if set(book_to_idx) != set(books["id"]):
        raise ValueError("Candidate book mapping and metadata do not align.")

    serving_dir.mkdir(parents=True, exist_ok=True)

    (serving_dir / "user_to_idx.json").write_text(
        json.dumps(user_to_idx),
        encoding="utf-8",
    )
    (serving_dir / "book_to_idx.json").write_text(
        json.dumps(book_to_idx),
        encoding="utf-8",
    )

    save_npz(serving_dir / "user_item_matrix.npz", user_item)
    save_npz(serving_dir / "item_similarity.npz", item_similarity)
    save_npz(serving_dir / "book_tfidf_matrix.npz", book_tfidf)
    save_npz(serving_dir / "content_profiles.npz", content_profiles)

    books.to_csv(serving_dir / "books_metadata.csv", index=False)

    create_artifact_manifest(serving_dir)

    serving_manifest = verify_artifact_manifest(serving_dir)

    if not serving_manifest["valid"]:
        raise ValueError(
            f"Serving manifest verification failed: {serving_manifest}"
        )

    return {
        "serving_dir": serving_dir,
        "manifest": serving_manifest,
        "weights": {
            "cf_weight": float(cf_weight),
            "content_weight": float(content_weight),
            "feedback_weight": float(feedback_weight),
        },
        "n_users": len(user_ids),
        "n_books": len(book_ids),
        "n_features": book_tfidf.shape[1],
    }
