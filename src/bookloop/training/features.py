
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer


def build_tag_features(
    book_tags_named: pd.DataFrame,
    min_tag_total_count: int = 100,
) -> dict:
    """Normalize tag names and build the tag-to-feature mapping."""

    tag_frequency = (
        book_tags_named
        .groupby(["tag_id", "tag_name"], as_index=False)["count"]
        .sum()
        .rename(columns={"count": "total_count"})
    )

    tag_frequency["feature_name"] = (
        tag_frequency["tag_name"]
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.replace(r"\s+", "-", regex=True)
    )

    tag_frequency = tag_frequency.loc[
        (tag_frequency["feature_name"] != "")
        & (
            tag_frequency["total_count"]
            >= min_tag_total_count
        )
    ].copy()

    feature_names = sorted(
        tag_frequency["feature_name"].unique()
    )

    feature_to_idx = {
        feature: index
        for index, feature in enumerate(feature_names)
    }

    tag_to_feature = tag_frequency[
        ["tag_id", "feature_name"]
    ].copy()

    return {
        "tag_frequency": tag_frequency,
        "feature_names": feature_names,
        "feature_to_idx": feature_to_idx,
        "tag_to_feature": tag_to_feature,
    }


def build_content_matrix(
    book_tags_named: pd.DataFrame,
    book_ids: np.ndarray,
    tag_features: dict,
) -> dict:
    """Build sparse book-tag counts and the TF-IDF item matrix."""

    feature_names = tag_features["feature_names"]
    feature_to_idx = tag_features["feature_to_idx"]
    tag_to_feature = tag_features["tag_to_feature"]

    content_assignments = book_tags_named.merge(
        tag_to_feature,
        on="tag_id",
        how="inner",
        validate="many_to_one",
    )

    content_assignments = (
        content_assignments
        .groupby(
            ["book_id", "feature_name"],
            as_index=False,
        )["count"]
        .sum()
    )

    book_to_idx = {
        book_id: index
        for index, book_id in enumerate(book_ids)
    }

    content_assignments["book_idx"] = (
        content_assignments["book_id"].map(book_to_idx)
    )

    content_assignments["feature_idx"] = (
        content_assignments["feature_name"].map(feature_to_idx)
    )

    if content_assignments[
        ["book_idx", "feature_idx"]
    ].isna().any().any():
        raise ValueError(
            "Some content assignments could not be indexed."
        )

    rows = content_assignments["book_idx"].to_numpy(
        dtype=np.int32
    )
    columns = content_assignments["feature_idx"].to_numpy(
        dtype=np.int32
    )
    values = np.log1p(
        content_assignments["count"].to_numpy(
            dtype=np.float32
        )
    )

    content_counts = csr_matrix(
        (values, (rows, columns)),
        shape=(len(book_ids), len(feature_names)),
        dtype=np.float32,
    )

    tfidf_transformer = TfidfTransformer(
        norm="l2",
        use_idf=True,
        smooth_idf=True,
    )

    item_tfidf = tfidf_transformer.fit_transform(
        content_counts
    ).tocsr()

    if content_counts.shape != item_tfidf.shape:
        raise ValueError("Content matrix and TF-IDF dimensions differ.")

    if content_counts.shape[0] != len(book_ids):
        raise ValueError("Content matrix does not cover all books.")

    return {
        "content_assignments": content_assignments,
        "content_counts": content_counts,
        "item_tfidf": item_tfidf,
        "tfidf_transformer": tfidf_transformer,
    }
