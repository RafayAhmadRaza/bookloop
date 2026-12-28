"""Personalized recommendations from a StoryGraph reading history."""

from __future__ import annotations

from collections import defaultdict
import re

import numpy as np
import pandas as pd
from bookloop.data.storygraph import (normalize_title,
find_related_catalogue_books)

def _book_id(value: object) -> str | None:
    """Normalize numeric book IDs read from CSV files."""
    if pd.isna(value):
        return None

    try:
        numeric = float(value)
        if numeric.is_integer():
            return str(int(numeric))
    except (TypeError, ValueError, OverflowError):
        pass

    return str(value).strip()


def _credited_authors(value: object) -> set[str]:
    """Return all credited authors in a Goodbooks author field."""
    if pd.isna(value):
        return set()

    return {
        author.strip().casefold()
        for author in str(value).split(",")
        if author.strip()
    }


def _is_collection_title(title: object) -> bool:
    """Identify boxed sets and multi-book collection editions."""
    if pd.isna(title):
        return False

    title = str(title)

    collection_terms = re.search(
        r"\b(?:boxed\s*set|box\s*set|boxset|omnibus|collection)\b",
        title,
        flags=re.IGNORECASE,
    )

    multi_book_range = re.search(
        r"(?:#\s*\d+\s*[-–]\s*\d+|"
        r"\bbooks?\s+\d+\s*[-–]\s*\d+)",
        title,
        flags=re.IGNORECASE,
    )

    return bool(collection_terms or multi_book_range)


def _diversify_recommendations(
    results: pd.DataFrame,
    top_n: int,
    author_limit: int | None = 2,
    series_limit: int | None = 2,
) -> pd.DataFrame:
    """Select high-scoring recommendations with author/series limits."""

    def select(author_cap, series_cap):
        selected = []
        author_counts = defaultdict(int)
        series_counts = defaultdict(int)

        for index, row in results.iterrows():
            authors = _credited_authors(row.get("authors", ""))
            title = str(row.get("title", ""))
            match = re.search(
                r"\(([^()]*),\s*#\s*\d+[^()]*\)\s*$",
                title,
            )
            series = match.group(1).strip().casefold() if match else None

            if author_cap is not None:
                if any(author_counts[author] >= author_cap for author in authors):
                    continue

            if series_cap is not None and series:
                if series_counts[series] >= series_cap:
                    continue

            selected.append(index)

            for author in authors:
                author_counts[author] += 1
            if series:
                series_counts[series] += 1

            if len(selected) == top_n:
                break

        return results.loc[selected]

    selected = select(author_limit, series_limit)
    if len(selected) < top_n:
        selected = select(author_limit, None)
    if len(selected) < top_n:
        selected = select(None, None)

    return selected.reset_index(drop=True)


class StoryGraphProfile:
    """Build a personal content profile from a StoryGraph mapping."""

    def __init__(
        self,
        recommender,
        mapping: pd.DataFrame,
        negative_weight: float = 1.0,
    ):
        if not 0 <= negative_weight <= 5:
            raise ValueError("negative_weight must be between 0 and 5.")

        required = {
            "match_status",
            "goodbooks_book_id",
            "read_status",
            "star_rating",
        }
        missing = required - set(mapping.columns)

        if missing:
            raise ValueError(
                f"StoryGraph mapping missing columns: {sorted(missing)}"
            )

        self.recommender = recommender
        self.negative_weight = negative_weight

        self.book_to_index = {
            book_id: index
            for index, book_id in enumerate(recommender.book_ids)
        }

        self.excluded_indices = set()
        self.positive_indices = []
        self.positive_weights = []
        self.negative_indices = []
        self.negative_weights = []

        self._build_profile(mapping)

    def _build_profile(self, mapping: pd.DataFrame):
        read_ratings = defaultdict(list)
        self.excluded_titles= set()
        for _, row in mapping.iterrows():
            if str(row["match_status"]).strip().casefold() != "matched":
                continue
            
            title = row.get("storygraph_title")

            if pd.notna(title):
                self.excluded_titles.add(normalize_title(title))


            book_id = _book_id(row["goodbooks_book_id"])
            if book_id is None:
                continue

            if book_id not in self.book_to_index:
                raise ValueError(
                    f"Matched Goodbooks ID {book_id} is absent "
                    "from the recommender catalogue."
                )

            index = self.book_to_index[book_id]

            # Exclude every matched book, regardless of reading status.
            self.excluded_indices.add(index)

            status = str(row["read_status"]).strip().casefold()
            if status != "read":
                continue

            # Exclude likely alternate editions of books already read.
            related_book_ids = find_related_catalogue_books(
                title,
                row.get("storygraph_author"),
                self.recommender.books,
            )

            for related_id in related_book_ids:
                index = self.book_to_index.get(str(related_id))
                if index is not None:
                    self.excluded_indices.add(index)

            rating = pd.to_numeric(
                row["star_rating"], errors="coerce"
            )

            if pd.isna(rating):
                continue

            if not 1 <= rating <= 5:
                raise ValueError(
                    f"Invalid StoryGraph rating for book {book_id}: {rating}"
                )

            read_ratings[book_id].append(float(rating))

        # Average repeated entries for the same Goodbooks book.
        self.book_ratings = {
            book_id: float(np.mean(ratings))
            for book_id, ratings in read_ratings.items()
        }

        for book_id, rating in self.book_ratings.items():
            index = self.book_to_index[book_id]
            weight = rating - 3.5

            if weight > 0:
                self.positive_indices.append(index)
                self.positive_weights.append(weight)
            elif weight < 0:
                self.negative_indices.append(index)
                self.negative_weights.append(abs(weight))

        self.positive_profile = self._weighted_profile(
            self.positive_indices,
            self.positive_weights,
        )
        self.negative_profile = self._weighted_profile(
            self.negative_indices,
            self.negative_weights,
        )

        if not self.positive_indices:
            raise ValueError(
                "No positive rated read books were found in StoryGraph."
            )

    def _weighted_profile(self, indices, weights):
        """Build and L2-normalize a weighted sparse-feature profile."""
        if not indices:
            return np.zeros(
                self.recommender.item_tfidf.shape[1],
                dtype=np.float32,
            )

        weighted = (
            self.recommender.item_tfidf[indices].T
            @ np.asarray(weights, dtype=np.float32)
        )

        profile = np.asarray(weighted).ravel().astype(np.float32)
        norm = np.linalg.norm(profile)

        if norm > 0:
            profile /= norm

        return profile

    def recommend(self, top_n: int = 10) -> pd.DataFrame:
        """Recommend books using positive and negative reading signals."""
        if not 1 <= top_n <= 100:
            raise ValueError("top_n must be between 1 and 100.")

        from bookloop.data.storygraph import normalize_title

        matrix = self.recommender.item_tfidf

        positive_scores = np.asarray(
            matrix @ self.positive_profile
        ).ravel()

        negative_scores = np.asarray(
            matrix @ self.negative_profile
        ).ravel()

        scores = (
            positive_scores
            - self.negative_weight * negative_scores
        )

        candidate_indices = np.flatnonzero(
            (positive_scores > 0)
            & ~np.isin(
                np.arange(len(self.recommender.book_ids)),
                list(self.excluded_indices),
            )
        )

        candidate_indices = np.asarray([
            index
            for index in candidate_indices
            if (
                normalize_title(
                    self.recommender.books.iloc[index]["title"]
                ) not in self.excluded_titles
                and not _is_collection_title(
                    self.recommender.books.iloc[index]["title"]
                )
            )
        ], dtype=int)

        if len(candidate_indices) == 0:
            raise ValueError(
                "No unseen books matched the positive StoryGraph profile."
            )

        ranked_indices = candidate_indices[
            np.argsort(scores[candidate_indices])[::-1]
        ]

        results = self.recommender.books.iloc[ranked_indices].copy()
        results["positive_score"] = positive_scores[ranked_indices]
        results["negative_score"] = negative_scores[ranked_indices]
        results["score"] = scores[ranked_indices]

        return _diversify_recommendations(results, top_n)
