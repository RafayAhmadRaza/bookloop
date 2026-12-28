
import numpy as np
import pandas as pd


def prepare_evaluation_data(
    train_ratings,
    validation_relevant,
    book_to_idx,
    book_ids,
    user_to_idx,
    random_seed=42,
    evaluation_user_limit=10_000,
):
    """Build training-only popularity and validation evaluation inputs."""

    popularity = np.bincount(
        train_ratings.book_id.map(book_to_idx).to_numpy(dtype=np.int32),
        minlength=len(book_ids),
    ).astype(np.float32)

    validation_by_user = (
        validation_relevant.groupby("user_id")["book_id"]
        .apply(lambda s: set(map(int, s)))
        .to_dict()
    )

    validation_user_ids = np.array(
        sorted(validation_by_user),
        dtype=np.int64,
    )

    if (
        evaluation_user_limit is not None
        and len(validation_user_ids) > evaluation_user_limit
    ):
        eval_rng = np.random.default_rng(random_seed)
        eval_user_ids = np.sort(
            eval_rng.choice(
                validation_user_ids,
                evaluation_user_limit,
                replace=False,
            )
        )
    else:
        eval_user_ids = validation_user_ids

    eval_user_indices = np.array(
        [user_to_idx[int(user_id)] for user_id in eval_user_ids],
        dtype=np.int32,
    )

    print(
        "Users with held-out relevant validation ratings:",
        len(validation_user_ids),
    )
    print(
        "Users evaluated for model/weight selection:",
        len(eval_user_ids),
    )

    return {
        "popularity": popularity,
        "validation_by_user": validation_by_user,
        "validation_user_ids": validation_user_ids,
        "eval_user_ids": eval_user_ids,
        "eval_user_indices": eval_user_indices,
    }


def row_to_dense(matrix, row_index):
    row = matrix.getrow(row_index)
    dense = np.zeros(matrix.shape[1], dtype=np.float32)
    dense[row.indices] = row.data
    return dense


def ranking_metrics(recommendations, relevant_map, book_ids, k=10):
    precisions, recalls, ndcgs, hits = [], [], [], []

    for user_id, ranked_book_indices in recommendations.items():
        relevant = relevant_map.get(int(user_id), set())

        if not relevant:
            continue

        ranked_book_ids = [
            int(book_ids[i])
            for i in ranked_book_indices[:k]
        ]

        hit_positions = [
            rank + 1
            for rank, book_id in enumerate(ranked_book_ids)
            if book_id in relevant
        ]

        hit_count = len(hit_positions)

        precisions.append(hit_count / k)
        recalls.append(hit_count / len(relevant))
        ndcgs.append(
            sum(
                1.0 / np.log2(position + 1)
                for position in hit_positions
            )
        )
        hits.append(float(hit_count > 0))

    return {
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"hit_rate@{k}": float(np.mean(hits)) if hits else 0.0,
        "evaluated_users": int(len(precisions)),
    }


def recommend_for_user(
    user_idx,
    cf_scores,
    content_scores,
    model_name,
    user_item,
    popularity,
    cf_weight=0.6,
    content_weight=0.4,
    k=10,
):
    seen = user_item.getrow(user_idx).indices

    if model_name == "popularity":
        scores = popularity.copy()
    elif model_name == "item_cf":
        scores = cf_scores.copy()
    elif model_name == "content":
        scores = content_scores.copy()
    elif model_name == "hybrid":
        cf_norm = cf_scores / (np.linalg.norm(cf_scores) + 1e-12)
        content_norm = content_scores / (
            np.linalg.norm(content_scores) + 1e-12
        )

        scores = (
            cf_weight * cf_norm
            + content_weight * content_norm
        )

        scores += (
            popularity / (popularity.max() + 1e-12)
        ) * 1e-7
    else:
        raise ValueError(model_name)

    scores[seen] = -np.inf

    if k >= len(scores):
        top = np.argsort(scores)[::-1]
    else:
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(scores[top])[::-1]]

    return top[:k]


def evaluate_all_models(
    user_item,
    item_similarity,
    item_tfidf,
    book_ids,
    user_ids,
    popularity,
    validation_by_user,
    eval_user_indices,
    cf_weight=0.6,
    content_weight=0.4,
    top_k=10,
    batch_size=256,
):
    model_names = ["popularity", "item_cf", "content", "hybrid"]
    recommendations = {name: {} for name in model_names}

    for offset in range(0, len(eval_user_indices), batch_size):
        batch_indices = eval_user_indices[
            offset:offset + batch_size
        ]

        batch_user_item = user_item[batch_indices]

        cf_batch = (
            batch_user_item @ item_similarity
        ).tocsr()

        content_profiles = (
            batch_user_item @ item_tfidf
        ).tocsr()

        content_batch = (
            content_profiles @ item_tfidf.T
        ).tocsr()

        for local_pos, user_idx in enumerate(batch_indices):
            cf_dense = row_to_dense(cf_batch, local_pos)
            content_dense = row_to_dense(
                content_batch,
                local_pos,
            )

            user_id = int(user_ids[user_idx])

            for name in model_names:
                recommendations[name][user_id] = recommend_for_user(
                    int(user_idx),
                    cf_dense,
                    content_dense,
                    name,
                    user_item,
                    popularity,
                    cf_weight,
                    content_weight,
                    top_k,
                )

        print(
            f"Evaluated "
            f"{min(offset + len(batch_indices), len(eval_user_indices)):,}/"
            f"{len(eval_user_indices):,} users"
        )

    metrics = {
        name: ranking_metrics(
            recommendations[name],
            validation_by_user,
            book_ids,
            top_k,
        )
        for name in model_names
    }

    return recommendations, pd.DataFrame(metrics).T

def recommend_with_cf_weight(
    user_idx,
    cf_scores,
    content_scores,
    cf_weight,
    user_item,
    popularity,
    k=10,
    feedback_scores=None,
    feedback_weight=0.0,
):
    content_weight = 1.0 - cf_weight

    cf_norm = cf_scores / (np.linalg.norm(cf_scores) + 1e-12)
    content_norm = content_scores / (
        np.linalg.norm(content_scores) + 1e-12
    )

    scores = (
        (1.0 - feedback_weight)
        * (cf_weight * cf_norm + content_weight * content_norm)
    )

    if feedback_weight > 0:
        if feedback_scores is None:
            raise ValueError(
                "feedback_scores are required when feedback_weight > 0"
            )

        feedback_norm = feedback_scores / (
            np.linalg.norm(feedback_scores) + 1e-12
        )

        scores += feedback_weight * feedback_norm

    scores += (
        popularity / (popularity.max() + 1e-12)
    ) * 1e-7

    scores[user_item.getrow(user_idx).indices] = -np.inf

    if k >= len(scores):
        top = np.argsort(scores)[::-1]
    else:
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(scores[top])[::-1]]

    return top[:k]

def evaluate_weight_grid(
    weight_values,
    evaluation_user_ids,
    relevant_map,
    user_to_idx,
    user_item,
    item_similarity,
    item_tfidf,
    book_ids,
    popularity,
    batch_size=256,
    top_k=10,
    feedback_scores=None,
    feedback_weight=0.0,
):
    if not 0.0 <= feedback_weight < 1.0:
        raise ValueError("feedback_weight must be between 0 and 1")

    if feedback_weight > 0:
        if feedback_scores is None:
            raise ValueError("feedback_scores are required")

        if len(weight_values) != 1:
            raise ValueError(
                "feedback evaluation requires exactly one CF weight"
            )

        feedback_scores = np.asarray(
            feedback_scores,
            dtype=np.float64,
        )

        if feedback_scores.shape != (len(book_ids),):
            raise ValueError(
                "feedback_scores must match the catalogue size"
            )

        if not np.isfinite(feedback_scores).all():
            raise ValueError("feedback_scores must be finite")

    user_indices = np.array(
        [user_to_idx[int(user_id)] for user_id in evaluation_user_ids],
        dtype=np.int32,
    )

    recs_by_weight = {
        float(weight): {} for weight in weight_values
    }

    feedback_recommendations = {}

    for offset in range(0, len(user_indices), batch_size):
        batch_indices = user_indices[offset:offset + batch_size]
        batch_user_item = user_item[batch_indices]

        cf_batch = (batch_user_item @ item_similarity).tocsr()

        content_profiles = (batch_user_item @ item_tfidf).tocsr()
        content_batch = (content_profiles @ item_tfidf.T).tocsr()

        for local_pos, user_idx in enumerate(batch_indices):
            cf_dense = row_to_dense(cf_batch, local_pos)
            content_dense = row_to_dense(content_batch, local_pos)

            user_id = int(evaluation_user_ids[offset + local_pos])

            for weight in weight_values:
                baseline_recommendations = recommend_with_cf_weight(
                    int(user_idx),
                    cf_dense,
                    content_dense,
                    float(weight),
                    user_item,
                    popularity,
                    top_k,
                )

                recs_by_weight[float(weight)][user_id] = (
                    baseline_recommendations
                )

                if feedback_weight > 0:
                    feedback_recommendations[user_id] = (
                        recommend_with_cf_weight(
                            int(user_idx),
                            cf_dense,
                            content_dense,
                            float(weight),
                            user_item,
                            popularity,
                            top_k,
                            feedback_scores=feedback_scores,
                            feedback_weight=feedback_weight,
                        )
                    )

        print(
            f"Scored "
            f"{min(offset + len(batch_indices), len(user_indices)):,}/"
            f"{len(user_indices):,} users"
        )

    rows = []

    for weight, recommendations in recs_by_weight.items():
        row = ranking_metrics(
            recommendations,
            relevant_map,
            book_ids,
            top_k,
        )
        row["cf_weight"] = weight
        row["content_weight"] = 1.0 - weight
        rows.append(row)

    results = (
        pd.DataFrame(rows)
        .set_index("cf_weight")
        .sort_index()
    )

    if feedback_weight > 0:
        return results, recs_by_weight, feedback_recommendations

    return results, recs_by_weight

def prepare_test_evaluation_data(
    test_relevant,
    random_seed=42,
    evaluation_user_limit=10_000,
):
    test_by_user = (
        test_relevant.groupby("user_id")["book_id"]
        .apply(lambda s: set(map(int, s)))
        .to_dict()
    )

    test_user_ids = np.array(
        sorted(test_by_user),
        dtype=np.int64,
    )

    if (
        evaluation_user_limit is not None
        and len(test_user_ids) > evaluation_user_limit
    ):
        test_rng = np.random.default_rng(random_seed + 1)
        final_test_user_ids = np.sort(
            test_rng.choice(
                test_user_ids,
                evaluation_user_limit,
                replace=False,
            )
        )
    else:
        final_test_user_ids = test_user_ids

    print(
        "Users with held-out relevant test ratings:",
        len(test_user_ids),
    )
    print(
        "Users evaluated on the independent test set:",
        len(final_test_user_ids),
    )

    return {
        "test_by_user": test_by_user,
        "test_user_ids": test_user_ids,
        "final_test_user_ids": final_test_user_ids,
    }
