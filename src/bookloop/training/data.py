
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_hybrid_splits(
    ratings_path: str | Path,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Reproduce BookLoop's positive-only hybrid and nested validation splits."""

    ratings = pd.read_parquet(ratings_path)

    positive = ratings.loc[ratings["rating"] >= 4].copy()
    positive = positive.drop_duplicates(
        subset=["user_id", "book_id"]
    ).reset_index(drop=True)

    hybrid_train_parts = []
    hybrid_test_parts = []

    for _, group in positive.groupby("user_id"):
        if len(group) < 2:
            hybrid_train_parts.append(group)
            continue

        train, test = train_test_split(
            group,
            test_size=0.2,
            random_state=random_state,
        )

        hybrid_train_parts.append(train)
        hybrid_test_parts.append(test)

    hybrid_train = pd.concat(
        hybrid_train_parts, ignore_index=True
    )
    hybrid_test = pd.concat(
        hybrid_test_parts, ignore_index=True
    )

    tuning_train_parts = []
    validation_parts = []

    for _, group in hybrid_train.groupby("user_id"):
        group = group.sample(
            frac=1,
            random_state=random_state,
        )

        if len(group) >= 2:
            n_val = max(1, round(len(group) * 0.10))
            n_val = min(n_val, len(group) - 1)

            validation_parts.append(group.iloc[:n_val])
            tuning_train_parts.append(group.iloc[n_val:])
        else:
            tuning_train_parts.append(group)

    tuning_train = pd.concat(
        tuning_train_parts, ignore_index=True
    )
    validation = pd.concat(
        validation_parts, ignore_index=True
    )

    user_ids = sorted(tuning_train["user_id"].unique())
    book_ids = sorted(tuning_train["book_id"].unique())

    user_to_idx = {
        user_id: idx for idx, user_id in enumerate(user_ids)
    }
    book_to_idx = {
        book_id: idx for idx, book_id in enumerate(book_ids)
    }

    tuning_train["user_idx"] = (
        tuning_train["user_id"].map(user_to_idx).astype("int32")
    )
    tuning_train["book_idx"] = (
        tuning_train["book_id"].map(book_to_idx).astype("int32")
    )

    validation["user_idx"] = validation["user_id"].map(user_to_idx)
    validation["book_idx"] = validation["book_id"].map(book_to_idx)

    validation = validation.dropna(
        subset=["user_idx", "book_idx"]
    ).copy()

    validation["user_idx"] = validation["user_idx"].astype("int32")
    validation["book_idx"] = validation["book_idx"].astype("int32")

    return {
        "hybrid_train": hybrid_train,
        "hybrid_test": hybrid_test,
        "tuning_train": tuning_train,
        "validation": validation,
    }
