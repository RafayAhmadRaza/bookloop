
from datetime import datetime, timezone
from pathlib import Path
import sqlite3


READING_STATUSES = {
    "read",
    "currently_reading",
}


class ReadingHistoryStore:
    """Persist private, user-specific reading history."""

    def __init__(
        self,
        db_path: str | Path = (
            "artifacts/reading_history/reading_history.sqlite3"
        ),
    ):
        self.db_path = Path(db_path)
        self.initialize()

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self):
        """Create reading history storage if it does not exist."""

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS reading_history (
                    user_id TEXT NOT NULL,
                    book_id TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK (
                            status IN ('read', 'currently_reading')
                        ),
                    started_at TEXT,
                    finished_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, book_id)
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_reading_history_user_status
                ON reading_history(user_id, status)
                """
            )

    def add_or_update(
        self,
        user_id: int | str,
        book_id: str,
        status: str,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> dict:
        """Add a book to a user's history or update its existing entry."""

        if isinstance(user_id, bool) or not str(user_id).strip():
            raise ValueError("User ID cannot be empty.")

        if not isinstance(book_id, str) or not book_id.strip():
            raise ValueError("Book ID cannot be empty.")

        if status not in READING_STATUSES:
            raise ValueError("Unsupported reading status.")

        for field_name, value in (
            ("started_at", started_at),
            ("finished_at", finished_at),
        ):
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{field_name} cannot be empty.")

        if status == "read" and finished_at is None:
            finished_at = datetime.now(timezone.utc).isoformat()

        now = datetime.now(timezone.utc).isoformat()

        entry = {
            "user_id": str(user_id),
            "book_id": book_id,
            "status": status,
            "started_at": started_at,
            "finished_at": finished_at,
            "created_at": now,
            "updated_at": now,
        }

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO reading_history (
                    user_id,
                    book_id,
                    status,
                    started_at,
                    finished_at,
                    created_at,
                    updated_at
                )
                VALUES (
                    :user_id,
                    :book_id,
                    :status,
                    :started_at,
                    :finished_at,
                    :created_at,
                    :updated_at
                )
                ON CONFLICT(user_id, book_id)
                DO UPDATE SET
                    status = excluded.status,
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at,
                    updated_at = excluded.updated_at
                """,
                entry,
            )

            row = connection.execute(
                """
                SELECT *
                FROM reading_history
                WHERE user_id = ? AND book_id = ?
                """,
                (entry["user_id"], book_id),
            ).fetchone()

        return dict(row)

    def get_history(
        self,
        user_id: int | str,
        status: str | None = None,
    ) -> list[dict]:
        """Retrieve one user's reading history."""

        if isinstance(user_id, bool) or not str(user_id).strip():
            raise ValueError("User ID cannot be empty.")

        if status is not None and status not in READING_STATUSES:
            raise ValueError("Unsupported reading status.")

        query = """
            SELECT *
            FROM reading_history
            WHERE user_id = ?
        """
        parameters = [str(user_id)]

        if status is not None:
            query += " AND status = ?"
            parameters.append(status)

        query += " ORDER BY updated_at DESC, book_id"

        with self._connect() as connection:
            rows = connection.execute(
                query,
                parameters,
            ).fetchall()

        return [dict(row) for row in rows]

    def get_read_book_ids(
        self,
        user_id: int | str,
    ) -> set[str]:
        """Return completed books for recommendation exclusion."""

        history = self.get_history(user_id, status="read")

        return {
            entry["book_id"]
            for entry in history
        }

    def delete_entry(
        self,
        user_id: int | str,
        book_id: str,
    ) -> bool:
        """Delete one book from a user's reading history."""

        if isinstance(user_id, bool) or not str(user_id).strip():
            raise ValueError("User ID cannot be empty.")

        if not isinstance(book_id, str) or not book_id.strip():
            raise ValueError("Book ID cannot be empty.")

        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM reading_history
                WHERE user_id = ? AND book_id = ?
                """,
                (str(user_id), book_id),
            )

        return cursor.rowcount > 0
    def get_excluded_book_ids(
        self,
        user_id: int | str,
    ) -> set[str]:
            """Return completed and currently-reading books."""

            history = self.get_history(user_id)

            return {
                entry["book_id"]
                for entry in history
                if entry["status"] in READING_STATUSES
            }