from typing import Any

import mlflow
import numpy as np
import pandas as pd
from zenml import pipeline, step
from zenml.materializers import CloudpickleMaterializer

from bookloop.training.goodbooks_data import prepare_goodbooks_data
from bookloop.training.interactions import prepare_interactions
from bookloop.training.features import (
    build_tag_features,
    build_content_matrix,
)
from bookloop.training.model import build_item_similarity
from bookloop.training.evaluation import (
    prepare_evaluation_data,
    evaluate_all_models,
    evaluate_weight_grid,
    prepare_test_evaluation_data,
)
from bookloop.training.artifacts import save_candidate_artifacts


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def prepare_data(
    data_dir: str,
    random_seed: int,
) -> Any:
    datasets = prepare_goodbooks_data(
        data_dir=data_dir,
        random_seed=random_seed,
    )

    for name, dataframe in datasets.items():
        if isinstance(dataframe, pd.DataFrame):
            print(f"{name}: {dataframe.shape}")

    return datasets


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def build_interactions(datasets: Any) -> Any:
    interactions = prepare_interactions(
        datasets["books"],
        datasets["ratings"],
        datasets["train_ratings"],
    )

    print("User-item matrix:", interactions["user_item"].shape)
    print("Training interactions:", interactions["user_item"].nnz)

    return interactions


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def build_features(
    datasets: Any,
    interactions: Any,
) -> Any:
    tag_features = build_tag_features(
        datasets["book_tags_named"],
    )

    content = build_content_matrix(
        datasets["book_tags_named"],
        interactions["book_ids"],
        tag_features,
    )

    print("Content matrix:", content["content_counts"].shape)
    print("Tag features:", len(tag_features["feature_names"]))

    return {
        "tag_features": tag_features,
        "content": content,
    }


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def train_item_similarity(interactions: Any) -> Any:
    item_similarity = build_item_similarity(
        interactions["user_item"],
    )

    print("Item similarity:", item_similarity.shape)
    print("Similarity entries:", item_similarity.nnz)

    return item_similarity


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def prepare_validation(
    datasets: Any,
    interactions: Any,
    random_seed: int,
) -> Any:
    return prepare_evaluation_data(
        train_ratings=datasets["train_ratings"],
        validation_relevant=datasets["validation_relevant"],
        book_to_idx=interactions["book_to_idx"],
        book_ids=interactions["book_ids"],
        user_to_idx=interactions["user_to_idx"],
        random_seed=random_seed,
        evaluation_user_limit=10_000,
    )


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def evaluate_models(
    interactions: Any,
    features: Any,
    item_similarity: Any,
    validation_data: Any,
) -> Any:
    recommendations, metrics = evaluate_all_models(
        user_item=interactions["user_item"],
        item_similarity=item_similarity,
        item_tfidf=features["content"]["item_tfidf"],
        book_ids=interactions["book_ids"],
        user_ids=interactions["user_ids"],
        popularity=validation_data["popularity"],
        validation_by_user=validation_data["validation_by_user"],
        eval_user_indices=validation_data["eval_user_indices"],
        top_k=10,
    )

    print("\nValidation metrics:")
    print(metrics.to_string())

    # Log the numeric validation results to the active MLflow run.
    for model_name, row in metrics.iterrows():
        for metric_name, value in row.items():
            if pd.notna(value) and isinstance(value, (int, float, np.number)):
                metric_key = (
                    f"validation_{model_name}_{metric_name}"
                    .lower()
                    .replace(" ", "_")
                    .replace("@", "_at_")
                )
                mlflow.log_metric(metric_key, float(value))

    return {
        "recommendations": recommendations,
        "metrics": metrics,
    }


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def tune_hybrid(
    interactions: Any,
    features: Any,
    item_similarity: Any,
    validation_data: Any,
) -> Any:
    weight_values = np.round(
        np.linspace(0.0, 1.0, 11),
        2,
    )

    weight_metrics, recommendations = evaluate_weight_grid(
        weight_values=weight_values,
        evaluation_user_ids=validation_data["eval_user_ids"],
        relevant_map=validation_data["validation_by_user"],
        user_to_idx=interactions["user_to_idx"],
        user_item=interactions["user_item"],
        item_similarity=item_similarity,
        item_tfidf=features["content"]["item_tfidf"],
        book_ids=interactions["book_ids"],
        popularity=validation_data["popularity"],
        batch_size=256,
        top_k=10,
    )

    weight_metrics = weight_metrics.sort_values(
        ["ndcg@10", "recall@10"],
        ascending=False,
    )

    best_cf_weight = float(weight_metrics.index[0])
    best_content_weight = 1.0 - best_cf_weight

    print("\nHybrid weight results:")
    print(weight_metrics.to_string())
    print(
        f"\nSelected weights: "
        f"CF={best_cf_weight:.2f}, "
        f"Content={best_content_weight:.2f}"
    )

    mlflow.log_metric("best_cf_weight", best_cf_weight)
    mlflow.log_metric("best_content_weight", best_content_weight)

    return {
        "weight_metrics": weight_metrics,
        "recommendations": recommendations,
        "best_cf_weight": best_cf_weight,
        "best_content_weight": best_content_weight,
    }


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def evaluate_test(
    datasets: Any,
    interactions: Any,
    features: Any,
    item_similarity: Any,
    validation_data: Any,
    tuned_weights: Any,
    random_seed: int,
) -> Any:
    test_data = prepare_test_evaluation_data(
        datasets["test_relevant"],
        random_seed=random_seed,
        evaluation_user_limit=10_000,
    )

    test_metrics, test_recommendations = evaluate_weight_grid(
        weight_values=[tuned_weights["best_cf_weight"]],
        evaluation_user_ids=test_data["final_test_user_ids"],
        relevant_map=test_data["test_by_user"],
        user_to_idx=interactions["user_to_idx"],
        user_item=interactions["user_item"],
        item_similarity=item_similarity,
        item_tfidf=features["content"]["item_tfidf"],
        book_ids=interactions["book_ids"],
        popularity=validation_data["popularity"],
        batch_size=256,
        top_k=10,
    )

    print("\nIndependent test metrics:")
    print(test_metrics.to_string())

    if len(test_metrics) != 1:
        raise RuntimeError(
            "Expected exactly one independent test result."
        )

    for metric_name, value in test_metrics.iloc[0].items():
        if pd.notna(value) and isinstance(value, (int, float, np.number)):
            metric_key = (
                f"test_{metric_name}"
                .lower()
                .replace("@", "_at_")
            )
            mlflow.log_metric(metric_key, float(value))

    return {
        "metrics": test_metrics,
        "recommendations": test_recommendations,
    }


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def save_artifacts(
    datasets: Any,
    interactions: Any,
    features: Any,
    item_similarity: Any,
    validation_results: Any,
    tuned_weights: Any,
    test_results: Any,
    candidate_dir: str,
    random_seed: int,
) -> Any:
    result = save_candidate_artifacts(
        candidate_dir=candidate_dir,
        user_item=interactions["user_item"],
        item_similarity=item_similarity,
        item_tfidf=features["content"]["item_tfidf"],
        content_counts=features["content"]["content_counts"],
        book_ids=interactions["book_ids"],
        user_ids=interactions["user_ids"],
        feature_names=features["tag_features"]["feature_names"],
        tag_to_feature=features["tag_features"]["tag_to_feature"],
        books_model=datasets["books"],
        metrics=validation_results["metrics"],
        weight_metrics=tuned_weights["weight_metrics"],
        final_test_metrics=test_results["metrics"],
        ratings_model=datasets["ratings"],
        train_ratings=datasets["train_ratings"],
        validation_ratings=datasets["validation_ratings"],
        test_ratings=datasets["test_ratings"],
        book_tags_model=datasets["book_tags"],
        tags_model=datasets["tags"],
        random_seed=random_seed,
        min_tag_total_count=100,
        item_cf_neighbors=100,
        top_k=10,
        hybrid_cf_weight=0.6,
        hybrid_content_weight=0.4,
        best_cf_weight=tuned_weights["best_cf_weight"],
        best_content_weight=tuned_weights["best_content_weight"],
    )

    # Return serializable values to ZenML rather than Path objects.
    return {
        "config": result["config"],
        "checks": result["checks"],
        "artifact_paths": [
            str(path) for path in result["artifact_paths"]
        ],
    }


@pipeline(name="bookloop_hybrid_training")
def hybrid_training_pipeline(
    data_dir: str = "data/raw/goodbooks-10k",
    candidate_dir: str = (
        "artifacts/candidates/goodbooks_v2_pipeline_test"
    ),
    random_seed: int = 42,
):
    datasets = prepare_data(
        data_dir=data_dir,
        random_seed=random_seed,
    )

    interactions = build_interactions(datasets)

    features = build_features(
        datasets,
        interactions,
    )

    item_similarity = train_item_similarity(interactions)

    validation_data = prepare_validation(
        datasets,
        interactions,
        random_seed,
    )

    validation_results = evaluate_models(
        interactions,
        features,
        item_similarity,
        validation_data,
    )

    tuned_weights = tune_hybrid(
        interactions,
        features,
        item_similarity,
        validation_data,
    )

    test_results = evaluate_test(
        datasets,
        interactions,
        features,
        item_similarity,
        validation_data,
        tuned_weights,
        random_seed,
    )

    save_artifacts(
        datasets,
        interactions,
        features,
        item_similarity,
        validation_results,
        tuned_weights,
        test_results,
        candidate_dir,
        random_seed,
    )