from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz


class GoodbooksV2Recommender:
    """Cold-start content-based recommender using Goodbooks v2 artifacts."""

    def __init__(
        self,
        artifact_dir: str | Path = (
            "artifacts/candidates/goodbooks_v2_pipeline_test"
        ),
    ):
        self.artifact_dir = Path(artifact_dir)
        self._load_artifacts()

    def _load_artifacts(self):
        base = self.artifact_dir

        required_files = [
            "item_tfidf.npz",
            "book_ids.csv",
            "content_features.csv",
            "books_metadata.csv",
        ]

        missing = [
            name for name in required_files
            if not (base / name).is_file()
        ]

        if missing:
            raise FileNotFoundError(
                f"Missing Goodbooks v2 artifacts in {base}: {missing}"
            )

        self.item_tfidf = load_npz(base / "item_tfidf.npz").tocsr()

        book_ids = pd.read_csv(base / "book_ids.csv")["book_id"]
        self.book_ids = book_ids.astype(str).tolist()

        features = pd.read_csv(base / "content_features.csv")
        features = features.sort_values("feature_index")

        expected_indices = np.arange(len(features))

        if not np.array_equal(
            features["feature_index"].to_numpy(),
            expected_indices,
        ):
            raise ValueError("Feature indices are not contiguous.")

        self.feature_names = features["feature_name"].astype(str).tolist()

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("Feature names are not unique.")

        self.feature_to_idx = {
            name: index
            for index, name in enumerate(self.feature_names)
        }

        metadata = pd.read_csv(base / "books_metadata.csv")
        metadata["book_id"] = metadata["book_id"].astype(str)

        if metadata["book_id"].duplicated().any():
            raise ValueError("Book metadata contains duplicate book IDs.")

        metadata = metadata.set_index("book_id")

        missing_books = set(self.book_ids) - set(metadata.index)

        if missing_books:
            raise ValueError(
                f"{len(missing_books)} matrix books are missing metadata."
            )

        # Reorder metadata to match the exact TF-IDF matrix row order.
        self.books = metadata.loc[self.book_ids].reset_index()

        expected_shape = (
            len(self.book_ids),
            len(self.feature_names),
        )

        if self.item_tfidf.shape != expected_shape:
            raise ValueError(
                f"TF-IDF shape {self.item_tfidf.shape} "
                f"does not match expected shape {expected_shape}."
            )

    def recommend(
        self,
        preferences: list[str],
        top_n: int = 10,
    ) -> pd.DataFrame:
        """Recommend books from selected content features."""

        if not 1 <= top_n <= 100:
            raise ValueError("top_n must be between 1 and 100.")

        if not preferences:
            raise ValueError("At least one preference is required.")

        unknown = sorted(set(preferences) - self.feature_to_idx.keys())

        if unknown:
            raise ValueError(f"Unknown preference features: {unknown}")

        # Build a preference vector in the trained feature-column space.
        profile = np.zeros(
            len(self.feature_names),
            dtype=np.float32,
        )

        for feature in set(preferences):
            profile[self.feature_to_idx[feature]] = 1.0

        # Normalize the profile before comparing it with book vectors.
        profile /= np.linalg.norm(profile)

        scores = np.asarray(
            self.item_tfidf @ profile
        ).ravel()

        # Ignore books with no overlap with the selected preferences.
        candidate_indices = np.flatnonzero(scores > 0)

        if len(candidate_indices) == 0:
            raise ValueError(
                "No books matched the selected preferences."
            )

        ranked_indices = candidate_indices[
            np.argsort(scores[candidate_indices])[::-1]
        ][:top_n]

        results = self.books.iloc[ranked_indices].copy()
        results["score"] = scores[ranked_indices]

        return results.reset_index(drop=True)

    def recommend_from_preferences(
        self,
        selected_preferences: list[str],
        top_n: int = 10,
    ) -> pd.DataFrame:
        """Recommend books from questionnaire preference categories."""

        from bookloop.recommenders.preferences import resolve_preferences

        features = resolve_preferences(
            selected_preferences=selected_preferences,
            available_features=set(self.feature_names),
        )

        return self.recommend(
            preferences=features,
            top_n=top_n,
        )