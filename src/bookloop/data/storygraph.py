"""Import and match StoryGraph exports against the Goodbooks catalogue."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

# Manually verified against the Goodbooks metadata.
MANUAL_OVERRIDES = {
    "harry potter and the order of the phoenix": 21,
    "the hobbit": 7,
    "the strange case of dr jekyll and mr hyde": 390,
    "alice s adventures in wonderland": 1725,
}

RELATED_TITLE_OVERRIDES = {
    "alice s adventures in wonderland": {
        "through the looking glass and what alice found there",
    },
}

def normalize_title(value: object) -> str:
    """Normalize a title for conservative exact matching."""
    if pd.isna(value):
        return ""

    value = unicodedata.normalize("NFKD", str(value))
    value = value.encode("ascii", "ignore").decode("ascii").casefold()
    value = re.sub(r"\([^)]*\)", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def normalize_author(value: object) -> str:
    """Normalize an author name for exact author-token matching."""
    if pd.isna(value):
        return ""

    value = unicodedata.normalize("NFKD", str(value))
    value = value.encode("ascii", "ignore").decode("ascii").casefold()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def _isbn_digits(value: object) -> str:
    """Convert common ISBN representations, including scientific notation."""
    if pd.isna(value):
        return ""

    raw = str(value).strip()
    if not raw:
        return ""

    try:
        if "e" in raw.casefold():
            raw = str(int(Decimal(raw)))
        elif raw.endswith(".0"):
            raw = raw[:-2]
    except (InvalidOperation, ValueError, OverflowError):
        return ""

    return re.sub(r"[^0-9Xx]", "", raw).upper()


def _isbn10_to_isbn13(isbn10: str) -> str:
    """Convert a 10-character ISBN to its 978-prefixed ISBN-13 form."""
    if len(isbn10) != 10:
        return ""

    base = "978" + isbn10[:9]
    checksum = sum(
        int(digit) * (1 if index % 2 == 0 else 3)
        for index, digit in enumerate(base)
    )
    return base + str((10 - checksum % 10) % 10)


def normalize_isbn(value: object) -> str:
    """Return a canonical ISBN-13 key where conversion is possible."""
    isbn = _isbn_digits(value)

    # Some CSV exports lose the leading zero from ISBN-10 values.
    if len(isbn) == 9 and isbn.isdigit():
        isbn = "0" + isbn

    if len(isbn) == 10:
        return _isbn10_to_isbn13(isbn)

    if len(isbn) == 13 and isbn.isdigit():
        return isbn

    return ""


def _author_tokens(value: object) -> set[str]:
    if pd.isna(value):
        return set()

    return {
        normalize_author(part)
        for part in str(value).split(",")
        if normalize_author(part)
    }


def find_related_catalogue_books(
    title: object,
    authors: object,
    catalogue: pd.DataFrame,
    similarity_threshold: float = 0.60,
) -> set[int]:
    """Find likely alternate catalogue entries for a known book."""
    normalized_title = normalize_title(title)
    source_authors = _author_tokens(authors)

    if not normalized_title or not source_authors:
        return set()

    if not 0.0 < similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be in (0, 1].")

    title_tokens = {
        token for token in normalized_title.split() if token != "s"
    }

    normalized_related_titles = {
        normalize_title(related_title)
        for related_title in RELATED_TITLE_OVERRIDES.get(
            normalized_title, set()
        )
    }

    related_ids = set()

    for _, book in catalogue.iterrows():
        catalogue_authors = _author_tokens(book.get("authors"))

        if not source_authors.intersection(catalogue_authors):
            continue

        candidate_titles = {
            normalize_title(book.get(column))
            for column in ("title", "original_title")
        }
        candidate_titles.discard("")

        # Check explicitly verified alternate titles first.
        if candidate_titles.intersection(normalized_related_titles):
            related_ids.add(int(book["book_id"]))
            continue

        # Otherwise, use conservative title-token similarity.
        for candidate_title in candidate_titles:
            candidate_tokens = {
                token
                for token in candidate_title.split()
                if token != "s"
            }

            if not candidate_tokens:
                continue

            intersection = len(title_tokens & candidate_tokens)
            union = len(title_tokens | candidate_tokens)
            similarity = intersection / union

            if similarity >= similarity_threshold:
                related_ids.add(int(book["book_id"]))
                break

    return related_ids

def _build_indexes(goodbooks: pd.DataFrame):
    isbn_index: dict[str, list[int]] = {}
    title_index: dict[str, list[int]] = {}

    for _, book in goodbooks.iterrows():
        book_id = int(book["book_id"])

        for column in ("isbn", "isbn13"):
            isbn = normalize_isbn(book.get(column))
            if isbn:
                isbn_index.setdefault(isbn, []).append(book_id)

        for column in ("title", "original_title"):
            title = normalize_title(book.get(column))
            if title:
                title_index.setdefault(title, []).append(book_id)

    return isbn_index, title_index


def match_storygraph_data(
    storygraph: pd.DataFrame,
    goodbooks: pd.DataFrame,
) -> pd.DataFrame:
    """Match in-memory StoryGraph data against Goodbooks metadata.

    All StoryGraph rows are preserved. Ambiguous and unmatched entries
    remain visible in the returned mapping.
    """
    storygraph = storygraph.copy()
    goodbooks = goodbooks.copy()

    required_sg = {"Title", "Authors", "ISBN/UID"}
    required_gb = {"book_id", "title", "authors", "isbn", "isbn13"}

    missing_sg = required_sg - set(storygraph.columns)
    missing_gb = required_gb - set(goodbooks.columns)

    if missing_sg:
        raise ValueError(f"StoryGraph CSV missing columns: {sorted(missing_sg)}")
    if missing_gb:
        raise ValueError(f"Goodbooks metadata missing columns: {sorted(missing_gb)}")

    if goodbooks["book_id"].duplicated().any():
        raise ValueError("Goodbooks metadata contains duplicate book_id values.")

    isbn_index, title_index = _build_indexes(goodbooks)
    goodbooks["book_id"] = goodbooks["book_id"].astype(int)
    books_by_id = goodbooks.set_index("book_id")

    overrides = {
        normalize_title(title): book_id
        for title, book_id in MANUAL_OVERRIDES.items()
    }

    records = []

    for row_number, book in storygraph.iterrows():
        title = normalize_title(book["Title"])
        isbn = normalize_isbn(book["ISBN/UID"])
        candidates = []

        # ISBN match first.
        if isbn:
            candidates = list(dict.fromkeys(isbn_index.get(isbn, [])))

        if len(candidates) == 1:
            matched_id = candidates[0]
            method = "isbn"

        else:
            # Try title and original-title indexes.
            candidates = list(dict.fromkeys(title_index.get(title, [])))

            # Apply an explicit override only if its ID exists.
            override_id = overrides.get(title)
            if (
                override_id is not None
                and override_id in books_by_id.index
            ):
                matched_id = override_id
                method = "manual_override"

            elif len(candidates) == 1:
                matched_id = candidates[0]
                method = "title"

            elif len(candidates) > 1:
                storygraph_authors = _author_tokens(book["Authors"])

                author_candidates = [
                    candidate_id
                    for candidate_id in candidates
                    if storygraph_authors
                    & _author_tokens(books_by_id.loc[candidate_id, "authors"])
                ]

                if len(author_candidates) == 1:
                    matched_id = author_candidates[0]
                    method = "title_author"
                else:
                    matched_id = None
                    method = "ambiguous"

            else:
                matched_id = None
                method = "unmatched"

        matched_book = (
            books_by_id.loc[matched_id]
            if matched_id is not None
            else None
        )

        records.append({
            "storygraph_row": row_number,
            "storygraph_title": book["Title"],
            "storygraph_author": book["Authors"],
            "storygraph_isbn": book["ISBN/UID"],
            "read_status": book.get("Read Status"),
            "star_rating": book.get("Star Rating"),
            "match_status": (
                "matched" if matched_id is not None
                else method
            ),
            "match_method": method,
            "goodbooks_book_id": matched_id,
            "goodbooks_title": (
                matched_book["title"] if matched_book is not None else None
            ),
            "goodbooks_authors": (
                matched_book["authors"] if matched_book is not None else None
            ),
            "candidate_ids": ";".join(map(str, candidates)),
        })

    mapping = pd.DataFrame(records)

    return mapping


def match_storygraph(
    storygraph_path: str | Path,
    goodbooks_path: str | Path,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Match StoryGraph and Goodbooks CSV files.

    Optionally save the resulting mapping to disk.
    """
    storygraph = pd.read_csv(
        storygraph_path,
        dtype={"ISBN/UID": "string"},
    )
    goodbooks = pd.read_csv(
        goodbooks_path,
        dtype={"isbn": "string", "isbn13": "string"},
    )

    mapping = match_storygraph_data(storygraph, goodbooks)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        mapping.to_csv(output_path, index=False)

    return mapping
