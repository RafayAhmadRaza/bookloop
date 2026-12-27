from pathlib import Path

import numpy as np
import pandas as pd
import requests


DATASET_BASE_URL = (
    "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master"
)

FILES = ("books.csv", "ratings.csv", "book_tags.csv", "tags.csv")

REQUIRED_COLUMNS = {
    "books": {"book_id", "goodreads_book_id", "title", "authors"},
    "ratings": {"user_id", "book_id", "rating"},
    "book_tags": {"goodreads_book_id", "tag_id", "count"},
    "tags": {"tag_id", "tag_name"},
}


def load_goodbooks_data(
    data_dir: str | Path = "data/raw/goodbooks-10k",
    download_if_missing: bool = True,
    base_url: str = DATASET_BASE_URL,
) -> dict[str, pd.DataFrame]:
    """Load the four Goodbooks-10k source CSVs.

    Missing or empty files are downloaded when download_if_missing is True.
    Existing non-empty files are reused.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    datasets = {}

    for filename in FILES:
        path = data_dir / filename

        if not path.exists() or path.stat().st_size == 0:
            if not download_if_missing:
                raise FileNotFoundError(
                    f"Required dataset file is missing or empty: {path}"
                )

            url = f"{base_url.rstrip('/')}/{filename}"

            try:
                response = requests.get(url, timeout=180)
                response.raise_for_status()
            except requests.RequestException as exc:
                raise RuntimeError(
                    f"Failed to download {filename} from {url}"
                ) from exc

            if not response.content:
                raise RuntimeError(
                    f"Downloaded file is empty: {filename}"
                )

            path.write_bytes(response.content)

        datasets[filename.removesuffix(".csv")] = pd.read_csv(path)

    return datasets


def validate_goodbooks_data(
    datasets: dict[str, pd.DataFrame],
) -> dict[str, int]:
    """Validate required columns and source-data integrity."""
    for name, required in REQUIRED_COLUMNS.items():
        if name not in datasets:
            raise ValueError(f"Missing dataset: {name}")

        missing = required - set(datasets[name].columns)

        if missing:
            raise ValueError(
                f"{name} is missing required columns: {sorted(missing)}"
            )

    books = datasets["books"]
    ratings = datasets["ratings"]
    book_tags = datasets["book_tags"]
    tags = datasets["tags"]

    if ratings[["user_id", "book_id", "rating"]].isna().any().any():
        raise ValueError("Ratings contain null values in required columns.")

    if not ratings["rating"].between(1, 5).all():
        raise ValueError("Ratings outside the expected 1..5 range.")

    if ratings.duplicated(["user_id", "book_id"]).any():
        raise ValueError("Duplicate user/book rating pairs found.")

    relationships = [
        (
            "ratings.book_id",
            ratings["book_id"],
            books["book_id"],
        ),
        (
            "book_tags.goodreads_book_id",
            book_tags["goodreads_book_id"],
            books["goodreads_book_id"],
        ),
        (
            "book_tags.tag_id",
            book_tags["tag_id"],
            tags["tag_id"],
        ),
    ]

    audit = {}

    for name, source, target in relationships:
        source_ids = set(source.dropna().astype("int64").unique())
        target_ids = set(target.dropna().astype("int64").unique())
        unmatched = source_ids - target_ids

        audit[f"{name}_unmatched"] = len(unmatched)

        if unmatched:
            raise ValueError(
                f"{name} contains {len(unmatched)} unmatched IDs."
            )

    audit["duplicate_rating_pairs"] = int(
        ratings.duplicated(["user_id", "book_id"]).sum()
    )
    audit["duplicate_book_tag_pairs"] = int(
        book_tags.duplicated(
            ["goodreads_book_id", "tag_id"]
        ).sum()
    )
    audit["negative_tag_counts"] = int(
        (book_tags["count"] < 0).sum()
    )

    return audit


def prepare_goodbooks_data(
    data_dir: str | Path = "data/raw/goodbooks-10k",
    random_seed: int = 42,
    download_if_missing: bool = True,
    base_url: str = DATASET_BASE_URL,
) -> dict[str, pd.DataFrame]:
    """Load, validate, clean and split Goodbooks-10k data.

    Users with fewer than three ratings remain entirely in training.
    Other users receive one validation and one test holdout.
    """
    datasets = load_goodbooks_data(
        data_dir=data_dir,
        download_if_missing=download_if_missing,
        base_url=base_url,
    )

    audit = validate_goodbooks_data(datasets)

    books_model = datasets["books"].copy()
    ratings_model = datasets["ratings"][
        ["user_id", "book_id", "rating"]
    ].copy()

    book_tags_model = datasets["book_tags"][
        ["goodreads_book_id", "tag_id", "count"]
    ].copy()

    book_tags_model = book_tags_model.loc[
        book_tags_model["count"] >= 0
    ].copy()

    book_tags_model = (
        book_tags_model
        .groupby(
            ["goodreads_book_id", "tag_id"],
            as_index=False,
            sort=False,
        )["count"]
        .max()
    )

    tags_model = datasets["tags"][["tag_id", "tag_name"]].copy()

    for frame, columns in [
        (books_model, ["book_id", "goodreads_book_id"]),
        (ratings_model, ["user_id", "book_id"]),
        (
            book_tags_model,
            ["goodreads_book_id", "tag_id", "count"],
        ),
        (tags_model, ["tag_id"]),
    ]:
        for column in columns:
            frame[column] = pd.to_numeric(
                frame[column], errors="raise"
            ).astype("int64")

    ratings_model["rating"] = pd.to_numeric(
        ratings_model["rating"], errors="raise"
    ).astype("float32")

    book_tags_model["count"] = pd.to_numeric(
        book_tags_model["count"], errors="raise"
    ).astype("float32")

    goodreads_to_internal = books_model.set_index(
        "goodreads_book_id"
    )["book_id"]

    book_tags_model["book_id"] = book_tags_model[
        "goodreads_book_id"
    ].map(goodreads_to_internal)

    if book_tags_model["book_id"].isna().any():
        raise ValueError(
            "Some book-tag assignments could not be mapped to internal book IDs."
        )

    book_tags_named = book_tags_model.merge(
        tags_model,
        on="tag_id",
        how="left",
        validate="many_to_one",
    )

    if book_tags_named["tag_name"].isna().any():
        raise ValueError("Some tag IDs have no matching tag name.")

    rng = np.random.default_rng(random_seed)
    ratings_model = ratings_model.reset_index(drop=True)

    train_indices = []
    validation_indices = []
    test_indices = []

    for _, group_indices in ratings_model.groupby(
        "user_id", sort=False
    ).indices.items():
        indices = np.asarray(group_indices, dtype=np.int64)

        if len(indices) < 3:
            train_indices.extend(indices.tolist())
            continue

        chosen = rng.choice(indices, size=2, replace=False)

        validation_indices.append(int(chosen[0]))
        test_indices.append(int(chosen[1]))

        held_out = set(map(int, chosen))

        train_indices.extend(
            index
            for index in indices
            if int(index) not in held_out
        )

    train_ratings = ratings_model.iloc[
        train_indices
    ].reset_index(drop=True)

    validation_ratings = ratings_model.iloc[
        validation_indices
    ].reset_index(drop=True)

    test_ratings = ratings_model.iloc[
        test_indices
    ].reset_index(drop=True)

    validation_relevant = validation_ratings.loc[
        validation_ratings["rating"] >= 4
    ].copy()

    test_relevant = test_ratings.loc[
        test_ratings["rating"] >= 4
    ].copy()

    return {
        "books": books_model,
        "ratings": ratings_model,
        "book_tags": book_tags_model,
        "tags": tags_model,
        "book_tags_named": book_tags_named,
        "train_ratings": train_ratings,
        "validation_ratings": validation_ratings,
        "test_ratings": test_ratings,
        "validation_relevant": validation_relevant,
        "test_relevant": test_relevant,
    }
