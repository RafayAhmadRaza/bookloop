
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.sparse import load_npz




class HybridRecommender:
    """Weighted Item-CF and TF-IDF hybrid book recommender."""

    def __init__(
        self,
        artifact_dir: str | Path = "artifacts/production/hybrid",
        cf_weight: float = 0.6,
        content_weight: float = 0.4,
    ):
        if not np.isclose(cf_weight + content_weight, 1.0):
            raise ValueError("CF and content weights must sum to 1.")

        self.artifact_dir = Path(artifact_dir)
        self.cf_weight = cf_weight
        self.content_weight = content_weight

        self._load_artifacts()

    def _load_artifacts(self):
        """Load trained matrices, mappings and book metadata."""

        base = self.artifact_dir

        required_files = [
            "user_to_idx.json",
            "book_to_idx.json",
            "user_item_matrix.npz",
            "item_similarity.npz",
            "content_profiles.npz",
            "book_tfidf_matrix.npz",
            "books_metadata.csv",
        ]

        missing = [name for name in required_files if not (base / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing recommender artifacts in {base}: {missing}"
            )

        with open(base / "user_to_idx.json", encoding="utf-8") as f:
            self.user_to_idx = json.load(f)

        with open(base / "book_to_idx.json", encoding="utf-8") as f:
            self.book_to_idx = json.load(f)

        self.user_item = load_npz(base / "user_item_matrix.npz")
        self.item_similarity = load_npz(base / "item_similarity.npz")
        self.content_profiles = load_npz(base / "content_profiles.npz")
        self.book_tfidf = load_npz(base / "book_tfidf_matrix.npz")

        self.books = pd.read_csv(base / "books_metadata.csv")

        self.idx_to_book = {
            index: book_id
            for book_id, index in self.book_to_idx.items()
        }

        self._validate_artifacts()

    def _validate_artifacts(self):
        """Check that all matrices and mappings are compatible."""

        n_users, n_books = self.user_item.shape

        expected_shapes = {
            "item_similarity": (n_books, n_books),
            "content_profiles": (n_users, self.book_tfidf.shape[1]),
            "book_tfidf": (n_books, self.book_tfidf.shape[1]),
        }

        actual_shapes = {
            "item_similarity": self.item_similarity.shape,
            "content_profiles": self.content_profiles.shape,
            "book_tfidf": self.book_tfidf.shape,
        }

        for name, expected in expected_shapes.items():
            if actual_shapes[name] != expected:
                raise ValueError(
                    f"{name} has shape {actual_shapes[name]}, "
                    f"expected {expected}"
                )

        if len(self.user_to_idx) != n_users:
            raise ValueError("User mapping size does not match user matrix.")

        if len(self.book_to_idx) != n_books:
            raise ValueError("Book mapping size does not match book matrix.")

        if not set(self.idx_to_book.values()).issubset(
            set(self.books["id"].astype(str))
        ):
            raise ValueError("Book mapping and metadata IDs do not match.")

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        maximum = scores.max()

        if maximum > 0:
            return scores / maximum

        return scores

    def recommend(self, user_id: int | str, top_n: int = 10) -> pd.DataFrame:
        """Generate top-N recommendations for a known user."""

        if top_n <= 0:
            raise ValueError("top_n must be greater than zero.")

        user_id = str(user_id)

        if user_id not in self.user_to_idx:
            raise ValueError(f"Unknown user ID: {user_id}")

        user_idx = self.user_to_idx[user_id]

        # Collaborative filtering scores
        cf_scores = (
            self.user_item[user_idx] @ self.item_similarity
        ).toarray().ravel()

        # Content-based scores
        content_scores = (
            self.content_profiles[user_idx] @ self.book_tfidf.T
        ).toarray().ravel()

        # Normalize and combine
        cf_scores = self._normalize(cf_scores)
        content_scores = self._normalize(content_scores)

        hybrid_scores = (
            self.cf_weight * cf_scores
            + self.content_weight * content_scores
        )

        # Exclude previously seen books
        seen_books = self.user_item[user_idx].indices
        hybrid_scores[seen_books] = -1

        # Retrieve top-N book indices
        top_indices = np.argsort(hybrid_scores)[-top_n:][::-1]

        # Convert matrix indices into internal book IDs
        top_book_ids = [
            self.idx_to_book[int(index)]
            for index in top_indices
        ]

        score_lookup = {
            self.idx_to_book[int(index)]: float(hybrid_scores[index])
            for index in top_indices
        }

        results = self.books[
            self.books["id"].astype(str).isin(top_book_ids)
        ].copy()

        results["score"] = (
            results["id"].astype(str).map(score_lookup)
        )

        results = results.sort_values("score", ascending=False)

        return results.reset_index(drop=True)
