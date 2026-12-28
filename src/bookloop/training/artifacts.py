
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import save_npz


def save_candidate_artifacts(
    candidate_dir,
    user_item,
    item_similarity,
    item_tfidf,
    content_counts,
    book_ids,
    user_ids,
    feature_names,
    tag_to_feature,
    books_model,
    metrics,
    weight_metrics,
    final_test_metrics,
    ratings_model,
    train_ratings,
    validation_ratings,
    test_ratings,
    book_tags_model,
    tags_model,
    random_seed=42,
    min_tag_total_count=100,
    item_cf_neighbors=100,
    top_k=10,
    hybrid_cf_weight=0.6,
    hybrid_content_weight=0.4,
    best_cf_weight=None,
    best_content_weight=None,
    best_feedback_weight=None,
    feedback_weight_metrics=None,
):
    """Save candidate recommender artifacts and validate their alignment."""

    candidate_dir = Path(candidate_dir)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    # Persist sparse matrices.
    save_npz(candidate_dir / "user_item_train.npz", user_item)
    save_npz(candidate_dir / "item_similarity.npz", item_similarity)
    save_npz(candidate_dir / "item_tfidf.npz", item_tfidf)
    save_npz(candidate_dir / "content_counts.npz", content_counts)

    # Persist exact item, user, and feature ordering.
    pd.DataFrame({"book_id": book_ids}).to_csv(
        candidate_dir / "book_ids.csv",
        index=False,
    )

    pd.DataFrame({"user_id": user_ids}).to_csv(
        candidate_dir / "user_ids.csv",
        index=False,
    )

    pd.DataFrame({
        "feature_index": np.arange(len(feature_names)),
        "feature_name": feature_names,
    }).to_csv(
        candidate_dir / "content_features.csv",
        index=False,
    )

    tag_to_feature.to_csv(
        candidate_dir / "tag_to_feature_lookup.csv",
        index=False,
    )

    books_model.to_csv(
        candidate_dir / "books_metadata.csv",
        index=False,
    )

    # Persist evaluation results.
    metrics.to_csv(candidate_dir / "validation_metrics.csv")
    weight_metrics.to_csv(
        candidate_dir / "hybrid_weight_tuning_validation.csv"
    )
    final_test_metrics.to_csv(
        candidate_dir / "selected_hybrid_test_metrics.csv"
    )

    # Persist training configuration and experiment provenance.
    config = {
        "dataset": "zygmuntz/goodbooks-10k",
        "random_seed": random_seed,
        "split": (
            "two random held-out ratings per eligible user: "
            "one validation and one test; no timestamp available"
        ),
        "min_tag_total_count": min_tag_total_count,
        "item_cf_neighbors": item_cf_neighbors,
        "top_k": top_k,
        "hybrid_cf_weight": hybrid_cf_weight,
        "hybrid_content_weight": hybrid_content_weight,
        "hybrid_weight_selection": (
            "validation NDCG@10, Recall@10 tie-breaker"
        ),
        "validation_cf_weight": (
            float(best_cf_weight)
            if best_cf_weight is not None else None
        ),
        "validation_content_weight": (
            float(best_content_weight)
            if best_content_weight is not None else None
        ),
        "feedback_weight_selection": "validation NDCG@10, Recall@10 tie-breaker",
        "validation_feedback_weight": (
            float(best_feedback_weight)
            if best_feedback_weight is not None else None
        ),
        "n_users": int(len(user_ids)),
        "n_books": int(len(book_ids)),
        "n_ratings": int(len(ratings_model)),
        "n_train_ratings": int(len(train_ratings)),
        "n_validation_ratings": int(len(validation_ratings)),
        "n_test_ratings": int(len(test_ratings)),
        "n_content_features": int(len(feature_names)),
        "item_similarity_nnz": int(item_similarity.nnz),
        "item_tfidf_nnz": int(item_tfidf.nnz),
    }

    (candidate_dir / "training_config.json").write_text(
        json.dumps(config, indent=2)
    )

    (candidate_dir / "validation_metrics.json").write_text(
        metrics.to_json(orient="index", indent=2)
    )

    (
        candidate_dir / "hybrid_weight_tuning_validation.json"
    ).write_text(
        weight_metrics.to_json(orient="index", indent=2)
    )

    # Persist feedback weight tuning results when provided.
    if feedback_weight_metrics is not None:
        feedback_weight_metrics.to_csv(
            candidate_dir / "feedback_weight_tuning_validation.csv"
        )

        (
            candidate_dir / "feedback_weight_tuning_validation.json"
        ).write_text(
            feedback_weight_metrics.to_json(
                orient="index",
                indent=2,
            )
        )

    (candidate_dir / "selected_hybrid_test_metrics.json").write_text(
        final_test_metrics.to_json(orient="index", indent=2)
    )

    print("Saved candidate artifacts to:", candidate_dir)

    for path in sorted(candidate_dir.iterdir()):
        print(path.name, f"({path.stat().st_size:,} bytes)")

    # Final integrity checks.
    final_checks = {
        "ratings_have_no_duplicate_user_book_pairs": (
            ratings_model.duplicated(["user_id", "book_id"]).sum() == 0
        ),
        "all_rating_books_align_to_metadata": (
            set(ratings_model.book_id).issubset(
                set(books_model.book_id)
            )
        ),
        "all_tag_goodreads_ids_align_to_metadata": (
            set(book_tags_model.goodreads_book_id).issubset(
                set(books_model.goodreads_book_id)
            )
        ),
        "all_tag_ids_align_to_dictionary": (
            set(book_tags_model.tag_id).issubset(
                set(tags_model.tag_id)
            )
        ),
        "tfidf_rows_match_book_order": (
            item_tfidf.shape[0] == len(book_ids)
        ),
        "item_similarity_rows_match_book_order": (
            item_similarity.shape[0] == len(book_ids)
        ),
        "feature_lookup_matches_tfidf_columns": (
            len(feature_names) == item_tfidf.shape[1]
        ),
        "candidate_directory_is_not_production": (
            "production" not in candidate_dir.parts
        ),
    }

    checks_frame = pd.Series(
        final_checks,
        name="passed",
    ).to_frame()

    print("\nFinal integrity checks:")
    print(checks_frame.to_string())

    assert all(final_checks.values()), (
        "One or more final integrity checks failed."
    )

    print("\nCandidate training run completed.")
    print(
        "Review validation_metrics.csv and example recommendations "
        "before considering promotion."
    )
    print("No files under artifacts/production/ were modified.")

    return {
        "config": config,
        "checks": final_checks,
        "artifact_paths": sorted(candidate_dir.iterdir()),
    }
