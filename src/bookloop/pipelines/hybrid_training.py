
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
from bookloop.training.feedback_eligibility import (
    assess_feedback_eligibility,
)
from bookloop.training.artifacts import save_candidate_artifacts
from bookloop.data.feedback import FeedbackStore
from bookloop.training.feedback import (
    load_feedback_dataset,
    prepare_feedback_training_dataset,
)
from bookloop.training.feedback_evaluation import evaluate_feedback

from bookloop.training.feedback_model import (
    aggregate_book_feedback,
    prepare_feedback_training_data as build_feedback_feature_data,
    evaluate_feedback_classifier,
    assess_feedback_classifier_candidate,
    fit_final_feedback_classifier,
    score_catalogue,
    save_feedback_classifier_candidate,
)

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
def prepare_feedback(
    feedback_db_path: str,
) -> Any:
    store = FeedbackStore(feedback_db_path)
    feedback = load_feedback_dataset(store)

    positive_count = int((feedback["preference"] == 1).sum())
    negative_count = int((feedback["preference"] == -1).sum())

    mlflow.log_metric("feedback_total", len(feedback))
    mlflow.log_metric("feedback_positive", positive_count)
    mlflow.log_metric("feedback_negative", negative_count)

    print("\nFeedback dataset:")
    print(f"Total eligible events: {len(feedback)}")
    print(f"Positive events: {positive_count}")
    print(f"Negative events: {negative_count}")

    return feedback


@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def evaluate_feedback_model(
    feedback_db_path: str,
    book_ids: Any,
) -> Any:
    """Evaluate collected feedback against the book catalogue."""

    store = FeedbackStore(feedback_db_path)
    events = store.get_feedback_events()

    results = evaluate_feedback(
        feedback_events=events,
        book_ids=book_ids,
    )

    overall = results["overall"]
    breakdown = results["by_model"]

    for metric_name, value in overall.items():
        if isinstance(value, (int, float, np.number)):
            mlflow.log_metric(
                f"feedback_eval_{metric_name}",
                float(value),
            )

    print("\nFeedback evaluation:")
    for metric_name, value in overall.items():
        print(f"{metric_name}: {value}")

    print("\nFeedback breakdown by model:")
    if breakdown.empty:
        print("No feedback available.")
    else:
        print(breakdown.to_string(index=False))

        for _, row in breakdown.iterrows():
            prefix = (
                f"feedback_eval_{row['source']}_"
                f"{row['model_version']}"
            )

            for metric_name in [
                "positive_rate",
                "negative_rate",
                "catalogue_coverage",
                "preference_events",
                "read_events",
            ]:
                mlflow.log_metric(
                    f"{prefix}_{metric_name}",
                    float(row[metric_name]),
                )

    return results

@step(
    enable_cache=False,
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def check_feedback_eligibility(
    feedback_db_path: str,
    min_feedback: int = 100,
    min_positive: int = 20,
    min_negative: int = 20,
) -> dict:
    """Assess whether enough new feedback exists for retraining."""

    store = FeedbackStore(feedback_db_path)

    feedback_events = store.get_feedback_events()
    processed_event_ids = store.get_processed_feedback_event_ids()

    result = assess_feedback_eligibility(
        feedback_events=feedback_events,
        processed_event_ids=processed_event_ids,
        min_feedback=min_feedback,
        min_positive=min_positive,
        min_negative=min_negative,
    )

    mlflow.log_metric(
        "new_feedback_total",
        result["total_feedback"],
    )
    mlflow.log_metric(
        "new_feedback_positive",
        result["positive_feedback"],
    )
    mlflow.log_metric(
        "new_feedback_negative",
        result["negative_feedback"],
    )
    mlflow.log_metric(
        "feedback_eligibility",
        int(result["eligible"]),
    )
    mlflow.log_metric(
        "processed_feedback_excluded",
        result["processed_events_excluded"],
    )

    print(
        "Feedback eligibility:",
        {
            "eligible": result["eligible"],
            "total": result["total_feedback"],
            "positive": result["positive_feedback"],
            "negative": result["negative_feedback"],
            "processed_excluded": result["processed_events_excluded"],
            "reasons": result["reasons"],
        },
    )

    return result


@step(
    enable_cache=False,
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def prepare_feedback_training_data(
    feedback_events: list[dict],
) -> dict:
    """Prepare eligible feedback events for candidate training."""

    dataset = prepare_feedback_training_dataset(feedback_events)

    return {
        "dataset": dataset,
        "event_ids": dataset["event_id"].tolist(),
    }


@step(output_materializers=CloudpickleMaterializer)
def build_feedback_classifier_data(
    feedback_dataset: pd.DataFrame,
    item_tfidf: Any,
    book_ids: Any,
) -> dict:
    """Build book-level training data for the feedback classifier."""

    aggregated = aggregate_book_feedback(feedback_dataset)

    training_data = build_feedback_feature_data(
        aggregated_feedback=aggregated,
        item_tfidf=item_tfidf,
        book_ids=book_ids,
    )

    print("\nFeedback classifier training data:")
    print(f"Books: {len(training_data['book_ids'])}")
    print(f"Positive: {int((training_data['y'] == 1).sum())}")
    print(f"Negative: {int((training_data['y'] == 0).sum())}")
    print(f"Feature matrix: {training_data['X'].shape}")

    return {
        **training_data,
        "aggregated_feedback": aggregated,
    }


@step(
    enable_cache=False,
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def evaluate_feedback_classifier_model(
    classifier_data: dict,
) -> dict:
    """Evaluate feedback classifier against a majority-class baseline."""

    results = evaluate_feedback_classifier(classifier_data)

    metrics = results["metrics"]

    for metric_name, value in metrics.items():
        mlflow.log_metric(
            f"feedback_classifier_{metric_name}",
            float(value),
        )

    print("\nFeedback classifier evaluation:")
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

    return {
        "metrics": metrics,
        "train_indices": results["train_indices"],
        "test_indices": results["test_indices"],
    }

@step(
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def assess_feedback_candidate(
    classifier_data: dict,
    evaluation: dict,
) -> dict:
    """Determine whether the evaluated classifier can become a candidate."""

    test_indices = evaluation["test_indices"]
    test_labels = classifier_data["y"][test_indices]

    result = assess_feedback_classifier_candidate(
        metrics=evaluation["metrics"],
        test_labels=test_labels,
    )

    mlflow.log_metric(
        "feedback_candidate_accepted",
        int(result["accepted"]),
    )

    print("\nFeedback candidate assessment:")
    print(result)

    return result


@step(
    enable_cache=False,
    experiment_tracker="bookloop_mlflow",
    output_materializers=CloudpickleMaterializer,
)
def save_feedback_candidate(
    classifier_data: dict,
    acceptance: dict,
    evaluation: dict,
    item_tfidf: Any,
    book_ids: Any,
    feedback_db_path: str,
    event_ids: list[str],
) -> dict:
    """Train, save, and checkpoint an accepted feedback candidate."""

    if not acceptance["accepted"]:
        raise ValueError(
            "Cannot save a rejected feedback classifier candidate."
        )

    # Use the active MLflow run as the training run identifier.
    active_run = mlflow.active_run()

    if active_run is None:
        raise RuntimeError(
            "No active MLflow run is available for feedback training."
        )

    training_run_id = active_run.info.run_id

    # Fit using all eligible feedback, not just the evaluation split.
    classifier = fit_final_feedback_classifier(
        classifier_data
    )

    # Score every book using the existing content TF-IDF matrix.
    catalogue_scores = score_catalogue(
        classifier=classifier,
        item_tfidf=item_tfidf,
        book_ids=book_ids,
    )

    candidate_dir = (
        f"artifacts/candidates/feedback_classifier/{training_run_id}"
    )

    # Save the candidate before marking any events as processed.
    saved = save_feedback_classifier_candidate(
        candidate_dir=candidate_dir,
        classifier=classifier,
        catalogue_scores=catalogue_scores,
        metrics=evaluation["metrics"],
        acceptance=acceptance,
        aggregated_feedback=classifier_data["aggregated_feedback"],
        event_ids=event_ids,
    )

    if not all(saved["checks"].values()):
        raise RuntimeError(
            "Feedback candidate integrity checks did not pass."
        )

    # Checkpoint only after successful artifact saving.
    store = FeedbackStore(feedback_db_path)

    processed_count = store.mark_feedback_events_processed(
        event_ids=event_ids,
        training_run_id=training_run_id,
    )

    print(f"Processed feedback events: {processed_count}")
    print(f"Training run ID: {training_run_id}")

    return {
        "candidate_dir": saved["candidate_dir"],
        "training_run_id": training_run_id,
        "processed_events": processed_count,
        "checks": saved["checks"],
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

    return {
        "config": result["config"],
        "checks": result["checks"],
        "artifact_paths": [
            str(path) for path in result["artifact_paths"]
        ],
    }


@pipeline(
    name="bookloop_hybrid_training",
    dynamic=True,
)
def hybrid_training_pipeline(
    data_dir: str = "data/raw/goodbooks-10k",
    candidate_dir: str = (
        "artifacts/candidates/goodbooks_v2_pipeline_test"
    ),
    feedback_db_path: str = "artifacts/feedback/feedback.sqlite3",
    random_seed: int = 42,
):
    datasets = prepare_data(
        data_dir=data_dir,
        random_seed=random_seed,
    )

    interactions = build_interactions(datasets)
    interactions_data = interactions.load()

    # Build content features before the feedback branch.
    features = build_features(
        datasets,
        interactions,
    )
    features_data = features.load()

    feedback_dataset = prepare_feedback(
        feedback_db_path=feedback_db_path,
    )

    feedback_evaluation = evaluate_feedback_model(
        feedback_db_path=feedback_db_path,
        book_ids=interactions_data["book_ids"],
    )

    feedback_eligibility = check_feedback_eligibility(
        feedback_db_path=feedback_db_path,
    )

    eligibility = feedback_eligibility.load()

    if eligibility["eligible"]:
        print(
            "Sufficient new feedback available. "
            "Preparing classifier data."
        )

        feedback_training_data = prepare_feedback_training_data(
            feedback_events=eligibility["eligible_events"],
        )
        feedback_training_data_result = feedback_training_data.load()

        print(
            f"Prepared {len(feedback_training_data_result['event_ids'])} "
            "feedback events."
        )

        classifier_data = build_feedback_classifier_data(
            feedback_dataset=feedback_training_data_result["dataset"],
            item_tfidf=features_data["content"]["item_tfidf"],
            book_ids=interactions_data["book_ids"],
        )

        classifier_data_result = classifier_data.load()

        print(
            "Classifier training matrix:",
            classifier_data_result["X"].shape,
        )

        labels = classifier_data_result["y"]

        positive_books = int((labels == 1).sum())
        negative_books = int((labels == 0).sum())

        print(
            "Distinct feedback books:",
            {
                "positive": positive_books,
                "negative": negative_books,
            },
        )

        if positive_books < 2 or negative_books < 2:
            print(
                "Skipping feedback classifier evaluation: "
                "at least two distinct books per class are required."
            )
        else:
            classifier_evaluation = evaluate_feedback_classifier_model(
                classifier_data=classifier_data_result,
            )

            evaluation_result = classifier_evaluation.load()

            candidate_assessment = assess_feedback_candidate(
                classifier_data=classifier_data_result,
                evaluation=evaluation_result,
            )

            candidate_assessment_result = candidate_assessment.load()

            if candidate_assessment_result["accepted"]:
                print("Feedback classifier passed candidate acceptance.")

                saved_candidate = save_feedback_candidate(
                    classifier_data=classifier_data_result,
                    acceptance=candidate_assessment_result,
                    evaluation=evaluation_result,
                    item_tfidf=features_data["content"]["item_tfidf"],
                    book_ids=interactions_data["book_ids"],
                    feedback_db_path=feedback_db_path,
                    event_ids=feedback_training_data_result["event_ids"],
                )

                saved_candidate.load()

            else:
                print(
                    "Feedback classifier rejected:",
                    candidate_assessment_result["reasons"],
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
