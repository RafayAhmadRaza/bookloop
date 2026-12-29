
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
        feedback_scores_path: str | Path | None = None,
        feedback_weight: float = 0.0,
        personal_feedback_weight: float = 0.15,
        min_personal_feedback_events: int = 3,
    ):
        if not np.isfinite(cf_weight) or not 0.0 <= cf_weight <= 1.0:
            raise ValueError("cf_weight must be finite and between 0 and 1.")

        if (
            not np.isfinite(content_weight)
            or not 0.0 <= content_weight <= 1.0
        ):
            raise ValueError(
                "content_weight must be finite and between 0 and 1."
            )

        if not np.isclose(cf_weight + content_weight, 1.0):
            raise ValueError("CF and content weights must sum to 1.")

        if (
            not np.isfinite(feedback_weight)
            or not 0.0 <= feedback_weight < 1.0
        ):
            raise ValueError(
                "feedback_weight must be finite and between 0 and 1."
            )

        if feedback_weight > 0 and feedback_scores_path is None:
            raise ValueError(
                "feedback_scores_path is required when feedback_weight is enabled."
            )

        if (
            not np.isfinite(personal_feedback_weight)
            or not 0.0 <= personal_feedback_weight < 1.0
        ):
            raise ValueError(
                "personal_feedback_weight must be finite "
                "and between 0 and 1."
            )

        if (
            not isinstance(min_personal_feedback_events, int)
            or isinstance(min_personal_feedback_events, bool)
            or min_personal_feedback_events < 1
        ):
            raise ValueError(
                "min_personal_feedback_events must be a positive integer."
            )

        self.personal_feedback_weight = personal_feedback_weight
        self.min_personal_feedback_events = min_personal_feedback_events


        self.artifact_dir = Path(artifact_dir)
        self.cf_weight = cf_weight
        self.content_weight = content_weight
        self.feedback_scores_path = (
            Path(feedback_scores_path)
            if feedback_scores_path is not None
            else None
        )
        self.feedback_weight = feedback_weight

        self._load_artifacts()
        self._load_feedback_scores()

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
    def _load_feedback_scores(self):
        """Load feedback scores and align them with production book indices."""

        self.feedback_scores = None

        if self.feedback_scores_path is None:
            return

        if not self.feedback_scores_path.is_file():
            raise FileNotFoundError(
                f"Feedback scores not found: {self.feedback_scores_path}"
            )

        scores = pd.read_csv(self.feedback_scores_path)

        required_columns = {"book_id", "preference_score"}
        missing_columns = required_columns - set(scores.columns)

        if missing_columns:
            raise ValueError(
                f"Feedback scores missing columns: {sorted(missing_columns)}"
            )

        scores["book_id"] = scores["book_id"].astype(str)

        if scores["book_id"].duplicated().any():
            raise ValueError("Feedback scores contain duplicate book IDs.")

        scores["preference_score"] = pd.to_numeric(
            scores["preference_score"],
            errors="coerce",
        )

        if not np.isfinite(scores["preference_score"]).all():
            raise ValueError("Feedback scores contain non-finite values.")

        if not scores["preference_score"].between(0, 1).all():
            raise ValueError("Feedback scores must be between 0 and 1.")

        score_lookup = scores.set_index("book_id")["preference_score"]

        production_ids = set(self.idx_to_book.values())
        feedback_ids = set(score_lookup.index)

        missing_ids = production_ids - feedback_ids
        extra_ids = feedback_ids - production_ids

        if missing_ids or extra_ids:
            raise ValueError(
                "Feedback and production catalogues do not match. "
                f"Missing: {len(missing_ids)}, extra: {len(extra_ids)}"
            )

        self.feedback_scores = np.array(
            [
                score_lookup[self.idx_to_book[index]]
                for index in range(len(self.idx_to_book))
            ],
            dtype=np.float64,
        )


    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        maximum = scores.max()

        if maximum > 0:
            return scores / maximum

        return scores

    def _personal_feedback_scores(
        self,
        feedback_events: list[dict],
    ) -> np.ndarray | None:
        """Calculate catalogue scores from one user's feedback."""

        feedback_weights = {
            "like": 1.0,
            "dislike": -1.0,
            "not_interested": -0.5,
        }

        weighted_profiles = []
        total_weight = 0.0

        for event in feedback_events:
            weight = feedback_weights.get(event.get("feedback_type"))
            if weight is None:
                continue

            book_idx = self.book_to_idx.get(str(event["book_id"]))
            if book_idx is None:
                continue

            weighted_profiles.append(
                weight * self.book_tfidf[book_idx]
            )
            total_weight += abs(weight)

        if not weighted_profiles or total_weight == 0:
            return None

        user_profile = sum(weighted_profiles) / total_weight

        scores = (
            user_profile @ self.book_tfidf.T
        ).toarray().ravel()

        return self._normalize(scores)

    def recommend(
        self,
        user_id: int | str,
        top_n: int = 10,
        exclude_book_ids: set[str] | None = None,
        feedback_events: list[dict] | None = None,
    ) -> pd.DataFrame:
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

        hybrid_scores = (1.0 - self.feedback_weight) * (
            self.cf_weight * cf_scores
            + self.content_weight * content_scores
        )

        # Apply aggregate feedback scores, if enabled
        if self.feedback_scores is not None:
            feedback_scores = self._normalize(self.feedback_scores)

            hybrid_scores += (
                self.feedback_weight * feedback_scores
            )

        # Keep only valid preference feedback from this user
        usable_feedback = [
            event
            for event in (feedback_events or [])
            if event.get("feedback_type") in {
                "like",
                "dislike",
                "not_interested",
            }
            and str(event.get("book_id", "")) in self.book_to_idx
        ]

        # Apply individual personalization before ranking
        if (
            self.personal_feedback_weight > 0
            and len(usable_feedback) >= self.min_personal_feedback_events
        ):
            personal_scores = self._personal_feedback_scores(
                usable_feedback
            )

            if personal_scores is not None:
                hybrid_scores = (
                    (1.0 - self.personal_feedback_weight) * hybrid_scores
                    + self.personal_feedback_weight * personal_scores
                )

        # Exclude books already present in the training history
        seen_books = self.user_item[user_idx].indices
        hybrid_scores[seen_books] = -1

        # Exclude additional user-specific reading history
        if exclude_book_ids:
            excluded_indices = [
                self.book_to_idx[book_id]
                for book_id in exclude_book_ids
                if book_id in self.book_to_idx
            ]

            hybrid_scores[excluded_indices] = -1

        # Retrieve top-N book indices using final personalized scores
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
