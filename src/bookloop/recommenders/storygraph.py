"""Personalized recommendations from a StoryGraph reading history."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from bookloop.data.storygraph import (
    find_related_catalogue_books,
    normalize_isbn,
    normalize_title,
)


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


def _private_book_id(
    title: object,
    author: object,
    isbn: object,
) -> str:
    """Generate a stable ID for a user's private StoryGraph book."""

    normalized_isbn = normalize_isbn(isbn)

    if normalized_isbn:
        identity = f"isbn:{normalized_isbn}"
    else:
        normalized_book_title = normalize_title(title) if pd.notna(title) else ""
        normalized_author = normalize_title(author) if pd.notna(author) else ""

        identity = f"title:{normalized_book_title}|author:{normalized_author}"

    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return f"storygraph:{digest}"


def _credited_authors(value: object) -> set[str]:
    """Return all credited authors in a Goodbooks author field."""
    if pd.isna(value):
        return set()

    return {
        author.strip().casefold() for author in str(value).split(",") if author.strip()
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
        feedback_events: list[dict] | None = None,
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
            raise ValueError(f"StoryGraph mapping missing columns: {sorted(missing)}")

        self.recommender = recommender
        self.negative_weight = negative_weight

        self.book_to_index = {
            book_id: index for index, book_id in enumerate(recommender.book_ids)
        }

        self.excluded_indices = set()
        self.positive_indices = []
        self.positive_weights = []
        self.negative_indices = []
        self.negative_weights = []
        self.positive_text_signals = []
        self.negative_text_signals = []
        self.private_candidates = []

        self._build_profile(mapping)
        self._build_feedback_signals(mapping, feedback_events or [])

        if not self.positive_indices and not self.positive_text_signals:
            raise ValueError(
                "No positive StoryGraph ratings or feedback signals were found."
            )

        self._build_text_profile()

    def _build_profile(self, mapping: pd.DataFrame):
        read_ratings = defaultdict(list)
        self.excluded_titles = set()
        seen_private_book_ids = set()
        for _, row in mapping.iterrows():
            match_status = str(row["match_status"]).strip().casefold()
            title = row.get("storygraph_title")
            author = row.get("storygraph_author")

            # Exclude imported titles regardless of their match status.
            if pd.notna(title):
                self.excluded_titles.add(normalize_title(title))

            status = str(row["read_status"]).strip().casefold()

            # Collect unique unmatched and ambiguous To-Read books.
            if (
                match_status in {"unmatched", "ambiguous"}
                and status.replace("_", "-").replace(" ", "-") == "to-read"
                and pd.notna(title)
                and str(title).strip()
            ):
                private_book_id = _private_book_id(
                    title,
                    author,
                    row.get("storygraph_isbn"),
                )

                if private_book_id not in seen_private_book_ids:
                    seen_private_book_ids.add(private_book_id)

                    self.private_candidates.append(
                        {
                            "title": str(title).strip(),
                            "authors": str(author).strip() if pd.notna(author) else "",
                            "isbn": row.get("storygraph_isbn"),
                            "source": "storygraph",
                            "private_book_id": private_book_id,
                        }
                    )

            # Only rated, read books contribute preference signals.
            if status == "read":
                rating = pd.to_numeric(row["star_rating"], errors="coerce")

                if pd.notna(rating):
                    if not 1 <= rating <= 5:
                        raise ValueError(
                            f"Invalid StoryGraph rating for book {title}: {rating}"
                        )

                    weight = float(rating) - 3.5

                    if weight != 0 and (
                        (pd.notna(title) and str(title).strip())
                        or (pd.notna(author) and str(author).strip())
                    ):
                        signal = {
                            "title": str(title) if pd.notna(title) else "",
                            "author": str(author) if pd.notna(author) else "",
                            "weight": abs(weight),
                        }

                        if weight > 0:
                            self.positive_text_signals.append(signal)
                        else:
                            self.negative_text_signals.append(signal)

            # Unmatched and ambiguous books still contribute text signals.
            # They simply have no Goodbooks tag-matrix row.
            if match_status != "matched":
                continue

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

            if status != "read":
                continue

            # Exclude likely alternate editions of books already read.
            related_book_ids = find_related_catalogue_books(
                title,
                author,
                self.recommender.books,
            )

            for related_id in related_book_ids:
                related_index = self.book_to_index.get(str(related_id))
                if related_index is not None:
                    self.excluded_indices.add(related_index)

            rating = pd.to_numeric(row["star_rating"], errors="coerce")

            if pd.notna(rating):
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

    def _build_feedback_signals(self, mapping, feedback_events):
        """Convert private StoryGraph feedback into text preference signals."""

        books_by_id = {}

        # Map private StoryGraph IDs to their imported book metadata.
        for _, row in mapping.iterrows():
            private_book_id = _private_book_id(
                row.get("storygraph_title"),
                row.get("storygraph_author"),
                row.get("storygraph_isbn"),
            )

            books_by_id[private_book_id] = {
                "title": row.get("storygraph_title", ""),
                "author": row.get("storygraph_author", ""),
            }

        # Map shared Goodbooks IDs to their catalogue metadata.
        for _, row in self.recommender.books.iterrows():
            book_id = _book_id(row["book_id"])

            if book_id is not None:
                books_by_id[book_id] = {
                    "title": row["title"],
                    "author": row["authors"],
                }

        feedback_weights = {
            "like": 1.0,
            "dislike": -1.0,
            "not_interested": -0.5,
        }

        for event in feedback_events:
            book_id = str(event["book_id"])
            feedback_type = event["feedback_type"]

            if book_id not in books_by_id:
                continue

            weight = feedback_weights.get(feedback_type)

            if weight is None:
                continue

            book = books_by_id[book_id]
            title = book["title"]
            author = book["author"]

            if not (
                (pd.notna(title) and str(title).strip())
                or (pd.notna(author) and str(author).strip())
            ):
                continue

            signal = {
                "title": str(title) if pd.notna(title) else "",
                "author": str(author) if pd.notna(author) else "",
                "weight": abs(weight),
            }

            if weight > 0:
                self.positive_text_signals.append(signal)
            else:
                self.negative_text_signals.append(signal)

    def _weighted_profile(self, indices, weights):
        """Build and L2-normalize a weighted sparse-feature profile."""
        if not indices:
            return np.zeros(
                self.recommender.item_tfidf.shape[1],
                dtype=np.float32,
            )

        weighted = self.recommender.item_tfidf[indices].T @ np.asarray(
            weights, dtype=np.float32
        )

        profile = np.asarray(weighted).ravel().astype(np.float32)
        norm = np.linalg.norm(profile)

        if norm > 0:
            profile /= norm

        return profile

    def _build_text_profile(self):
        """Build private TF-IDF profiles from book titles and authors."""
        books = self.recommender.books

        catalogue_documents = (
            books["title"].fillna("").astype(str)
            + " "
            + books["authors"].fillna("").astype(str)
        ).tolist()

        private_documents = [
            f"{candidate['title']} {candidate['authors']}"
            for candidate in self.private_candidates
        ]

        signals = self.positive_text_signals + self.negative_text_signals

        signal_documents = [
            f"{signal['title']} {signal['author']}" for signal in signals
        ]

        self.text_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )

        self.text_vectorizer.fit(
            catalogue_documents + signal_documents + private_documents
        )

        self.text_item_matrix = self.text_vectorizer.transform(catalogue_documents)

        if private_documents:
            self.private_text_matrix = self.text_vectorizer.transform(private_documents)
        else:
            from scipy.sparse import csr_matrix

            self.private_text_matrix = csr_matrix(
                (0, len(self.text_vectorizer.get_feature_names_out())),
                dtype=np.float32,
            )
            signal_vectors = self.text_vectorizer.transform(signal_documents)

        positive_count = len(self.positive_text_signals)

        self.positive_text_profile = self._weighted_text_profile(
            signal_vectors[:positive_count],
            [signal["weight"] for signal in self.positive_text_signals],
        )

        self.negative_text_profile = self._weighted_text_profile(
            signal_vectors[positive_count:],
            [signal["weight"] for signal in self.negative_text_signals],
        )

    def _weighted_text_profile(self, vectors, weights):
        """Build an L2-normalized weighted text preference profile."""
        if not weights:
            return None

        weighted = vectors.T @ np.asarray(
            weights,
            dtype=np.float32,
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

        matrix = self.recommender.item_tfidf

        # Existing tag-based scores.
        tag_positive_scores = np.asarray(matrix @ self.positive_profile).ravel()

        tag_negative_scores = np.asarray(matrix @ self.negative_profile).ravel()

        # Private title/author-based scores.
        text_positive_scores = np.zeros(len(self.recommender.book_ids))
        text_negative_scores = np.zeros(len(self.recommender.book_ids))

        if self.positive_text_profile is not None:
            text_positive_scores = np.asarray(
                self.text_item_matrix @ self.positive_text_profile
            ).ravel()

        if self.negative_text_profile is not None:
            text_negative_scores = np.asarray(
                self.text_item_matrix @ self.negative_text_profile
            ).ravel()

        # Average the available positive scoring signals.
        # Average only active positive scoring channels.
        positive_channels = []

        if self.positive_indices:
            positive_channels.append(tag_positive_scores)

        if self.positive_text_profile is not None:
            positive_channels.append(text_positive_scores)

        positive_scores = np.mean(positive_channels, axis=0)

        # Average only active negative scoring channels.
        negative_channels = []

        if self.negative_indices:
            negative_channels.append(tag_negative_scores)

        if self.negative_text_profile is not None:
            negative_channels.append(text_negative_scores)

        negative_scores = (
            np.mean(negative_channels, axis=0)
            if negative_channels
            else np.zeros(len(self.recommender.book_ids))
        )
        scores = positive_scores - self.negative_weight * negative_scores

        # Score private StoryGraph candidates.
        private_results = pd.DataFrame()

        if self.private_candidates:
            private_positive_scores = np.zeros(len(self.private_candidates))
            private_negative_scores = np.zeros(len(self.private_candidates))

            if self.positive_text_profile is not None:
                private_positive_scores = np.asarray(
                    self.private_text_matrix @ self.positive_text_profile
                ).ravel()

            if self.negative_text_profile is not None:
                private_negative_scores = np.asarray(
                    self.private_text_matrix @ self.negative_text_profile
                ).ravel()

            private_scores = (
                private_positive_scores - self.negative_weight * private_negative_scores
            )

            private_results = pd.DataFrame(self.private_candidates)
            private_results["private_book_id"] = [
                candidate["private_book_id"] for candidate in self.private_candidates
            ]
            private_results["positive_score"] = private_positive_scores
            private_results["negative_score"] = private_negative_scores
            private_results["score"] = private_scores

            private_results = private_results.loc[
                private_results["positive_score"] > 0
            ].copy()

        candidate_indices = np.flatnonzero(
            (positive_scores > 0)
            & ~np.isin(
                np.arange(len(self.recommender.book_ids)),
                list(self.excluded_indices),
            )
        )

        candidate_indices = np.asarray(
            [
                index
                for index in candidate_indices
                if (
                    normalize_title(self.recommender.books.iloc[index]["title"])
                    not in self.excluded_titles
                    and not _is_collection_title(
                        self.recommender.books.iloc[index]["title"]
                    )
                )
            ],
            dtype=int,
        )

        if len(candidate_indices) == 0:
            raise ValueError("No unseen books matched the positive StoryGraph profile.")

        ranked_indices = candidate_indices[np.argsort(scores[candidate_indices])[::-1]]

        results = self.recommender.books.iloc[ranked_indices].copy()
        results["source"] = "goodbooks"
        results["private_book_id"] = None
        results["positive_score"] = positive_scores[ranked_indices]
        results["negative_score"] = negative_scores[ranked_indices]
        results["score"] = scores[ranked_indices]

        if not private_results.empty:
            results = pd.concat(
                [results, private_results],
                ignore_index=True,
                sort=False,
            )

        results = results.sort_values(
            "score",
            ascending=False,
        )

        return _diversify_recommendations(results, top_n)
