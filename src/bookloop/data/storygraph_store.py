import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

STORYGRAPH_COLUMNS = [
    "storygraph_row",
    "storygraph_title",
    "storygraph_author",
    "storygraph_isbn",
    "read_status",
    "star_rating",
    "match_status",
    "match_method",
    "goodbooks_book_id",
    "goodbooks_title",
    "goodbooks_authors",
    "candidate_ids",
]


class StoryGraphStore:
    """Persist private, user-specific StoryGraph catalogue imports."""

    def __init__(
        self,
        db_path: str | Path = ("artifacts/storygraph/storygraph.sqlite3"),
    ):
        self.db_path = Path(db_path)
        self.initialize()

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self):
        """Create StoryGraph storage if it does not exist."""

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS storygraph_books (
                    user_id TEXT NOT NULL,
                    storygraph_row INTEGER NOT NULL,
                    storygraph_title TEXT,
                    storygraph_author TEXT,
                    storygraph_isbn TEXT,
                    read_status TEXT,
                    star_rating REAL,
                    match_status TEXT NOT NULL,
                    match_method TEXT,
                    goodbooks_book_id TEXT,
                    goodbooks_title TEXT,
                    goodbooks_authors TEXT,
                    candidate_ids TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, storygraph_row)
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_storygraph_books_user_match
                ON storygraph_books(user_id, match_status)
                """
            )

    @staticmethod
    def _validate_user_id(user_id: int | str) -> str:
        if user_id is None or isinstance(user_id, bool) or not str(user_id).strip():
            raise ValueError("User ID cannot be empty.")

        return str(user_id)

    @staticmethod
    def _db_value(value):
        """Convert pandas missing values into SQLite-compatible NULLs."""

        if pd.isna(value):
            return None

        return value

    def replace_user_import(
        self,
        user_id: int | str,
        mapping: pd.DataFrame,
    ) -> int:
        """Replace one user's complete StoryGraph import."""

        user_id = self._validate_user_id(user_id)

        if not isinstance(mapping, pd.DataFrame):
            raise ValueError("StoryGraph mapping must be a DataFrame.")

        missing = set(STORYGRAPH_COLUMNS) - set(mapping.columns)

        if missing:
            raise ValueError(f"StoryGraph mapping missing columns: {sorted(missing)}")

        if mapping.empty:
            raise ValueError("StoryGraph mapping cannot be empty.")

        now = datetime.now(UTC).isoformat()

        records = []

        for index, row in mapping.iterrows():
            record = {
                column: self._db_value(row[column]) for column in STORYGRAPH_COLUMNS
            }

            record["storygraph_row"] = (
                int(record["storygraph_row"])
                if record["storygraph_row"] is not None
                else int(index)
            )

            if record["match_status"] is None:
                raise ValueError("Match status cannot be empty.")

            if record["star_rating"] is not None:
                record["star_rating"] = float(record["star_rating"])

            if record["goodbooks_book_id"] is not None:
                record["goodbooks_book_id"] = str(record["goodbooks_book_id"])

            record["user_id"] = user_id
            record["created_at"] = now
            record["updated_at"] = now

            records.append(record)

        with self._connect() as connection:
            connection.execute(
                "DELETE FROM storygraph_books WHERE user_id = ?",
                (user_id,),
            )

            connection.executemany(
                """
                INSERT INTO storygraph_books (
                    user_id,
                    storygraph_row,
                    storygraph_title,
                    storygraph_author,
                    storygraph_isbn,
                    read_status,
                    star_rating,
                    match_status,
                    match_method,
                    goodbooks_book_id,
                    goodbooks_title,
                    goodbooks_authors,
                    candidate_ids,
                    created_at,
                    updated_at
                )
                VALUES (
                    :user_id,
                    :storygraph_row,
                    :storygraph_title,
                    :storygraph_author,
                    :storygraph_isbn,
                    :read_status,
                    :star_rating,
                    :match_status,
                    :match_method,
                    :goodbooks_book_id,
                    :goodbooks_title,
                    :goodbooks_authors,
                    :candidate_ids,
                    :created_at,
                    :updated_at
                )
                """,
                records,
            )

        return len(records)

    def get_user_mapping(
        self,
        user_id: int | str,
    ) -> pd.DataFrame:
        """Retrieve one user's complete StoryGraph mapping."""

        user_id = self._validate_user_id(user_id)

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    storygraph_row,
                    storygraph_title,
                    storygraph_author,
                    storygraph_isbn,
                    read_status,
                    star_rating,
                    match_status,
                    match_method,
                    goodbooks_book_id,
                    goodbooks_title,
                    goodbooks_authors,
                    candidate_ids
                FROM storygraph_books
                WHERE user_id = ?
                ORDER BY storygraph_row
                """,
                (user_id,),
            ).fetchall()

        return pd.DataFrame(
            [dict(row) for row in rows],
            columns=STORYGRAPH_COLUMNS,
        )

    def delete_user_import(
        self,
        user_id: int | str,
    ) -> bool:
        """Delete one user's StoryGraph import."""

        user_id = self._validate_user_id(user_id)

        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM storygraph_books
                WHERE user_id = ?
                """,
                (user_id,),
            )

        return cursor.rowcount > 0
