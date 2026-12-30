import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

FEEDBACK_TYPES = {
    "like",
    "dislike",
    "read",
    "not_interested",
}

FEEDBACK_SOURCES = {"hybrid", "cold_start", "storygraph"}


class FeedbackStore:
    """Persist recommendation feedback in a local SQLite database."""

    def __init__(
        self,
        db_path: str | Path = "artifacts/feedback/feedback.sqlite3",
    ):
        self.db_path = Path(db_path)
        self.initialize()

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self):
        """Create the feedback tables if they do not exist."""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_events (
                    event_id TEXT PRIMARY KEY,
                    recommendation_id TEXT NOT NULL,
                    book_id TEXT NOT NULL,
                    feedback_type TEXT NOT NULL
                        CHECK (
                            feedback_type IN (
                                'like',
                                'dislike',
                                'read',
                                'not_interested'
                            )
                        ),
                    rating INTEGER
                        CHECK (
                            rating IS NULL OR
                            rating BETWEEN 1 AND 5
                        ),
                    source TEXT NOT NULL
                        CHECK (
                            source IN ('hybrid', 'cold_start','storygraph')
                        ),
                    model_version TEXT NOT NULL,
                    session_id TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_feedback_recommendation
                ON feedback_events(recommendation_id)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_feedback_created_at
                ON feedback_events(created_at)
                """
            )

            connection.execute(
                """
                    CREATE TABLE IF NOT EXISTS recommendation_batches (
                        recommendation_id TEXT PRIMARY KEY,
                        user_id TEXT,
                        source TEXT NOT NULL
                            CHECK (source IN ('hybrid', 'cold_start', 'storygraph')),
                        model_version TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                """
            )
            batch_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(recommendation_batches)"
                ).fetchall()
            }

            if "user_id" not in batch_columns:
                connection.execute(
                    "ALTER TABLE recommendation_batches ADD COLUMN user_id TEXT"
                )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS recommendation_batch_books (
                    recommendation_id TEXT NOT NULL,
                    book_id TEXT NOT NULL,
                    PRIMARY KEY (recommendation_id, book_id),
                    FOREIGN KEY (recommendation_id)
                        REFERENCES recommendation_batches(recommendation_id)
                        ON DELETE CASCADE
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS processed_feedback_events (
                    event_id TEXT PRIMARY KEY,
                    training_run_id TEXT NOT NULL,
                    processed_at TEXT NOT NULL
                )
                """
            )

            self._migrate_storygraph_source(connection)

            schemas = connection.execute("""
                SELECT name, sql
                FROM sqlite_master
                WHERE type = 'table'
                AND name IN ('feedback_events', 'recommendation_batches')
            """).fetchall()

            for row in schemas:
                print(row["name"], "'storygraph'" in row["sql"])

    def create_recommendation_batch(
        self,
        book_ids: list[str],
        source: str,
        model_version: str,
        user_id: int | str | None = None,
    ) -> dict:
        """Record a recommendation response and its recommended books."""

        if source not in FEEDBACK_SOURCES:
            raise ValueError("Unsupported recommendation source.")

        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("Model version cannot be empty.")

        if not book_ids:
            raise ValueError("At least one book ID is required.")

        if any(
            not isinstance(book_id, str) or not book_id.strip() for book_id in book_ids
        ):
            raise ValueError("Book IDs cannot be empty.")

        if len(set(book_ids)) != len(book_ids):
            raise ValueError("Duplicate book IDs are not allowed.")

        if user_id is not None:
            user_id = str(user_id).strip()

            if not user_id:
                raise ValueError("User ID cannot be empty")

        batch = {
            "recommendation_id": str(uuid4()),
            "user_id": user_id,
            "source": source,
            "model_version": model_version,
            "created_at": datetime.now(UTC).isoformat(),
            "book_ids": book_ids,
        }

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO recommendation_batches (
                    recommendation_id,
                    user_id,
                    source,
                    model_version,
                    created_at
                )
                VALUES (
                    :recommendation_id,
                    :user_id,
                    :source,
                    :model_version,
                    :created_at
                )
                """,
                batch,
            )

            connection.executemany(
                """
                INSERT INTO recommendation_batch_books (
                    recommendation_id,
                    book_id
                )
                VALUES (?, ?)
                """,
                [(batch["recommendation_id"], book_id) for book_id in book_ids],
            )

        return batch

    def was_recommended(
        self,
        recommendation_id: str,
        book_id: str,
    ) -> bool:
        """Check whether a book belongs to a recorded recommendation."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM recommendation_batch_books
                WHERE recommendation_id = ?
                AND book_id = ?
                """,
                (recommendation_id, book_id),
            ).fetchone()

        return row is not None

    def get_recommendation_batch(
        self,
        recommendation_id: str,
    ) -> dict | None:
        """Retrieve metadata for a recommendation batch."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT recommendation_id, source, model_version
                FROM recommendation_batches
                WHERE recommendation_id = ?
                """,
                (recommendation_id,),
            ).fetchone()

        return dict(row) if row is not None else None

    def add_feedback(
        self,
        recommendation_id: str,
        book_id: str,
        feedback_type: str,
        source: str,
        model_version: str,
        rating: int | None = None,
        session_id: str | None = None,
    ) -> dict:
        """Validate and persist one feedback event."""

        if feedback_type not in FEEDBACK_TYPES:
            raise ValueError("Unsupported feedback type.")

        if source not in FEEDBACK_SOURCES:
            raise ValueError("Unsupported feedback source.")

        if rating is not None:
            if (
                isinstance(rating, bool)
                or not isinstance(rating, int)
                or not 1 <= rating <= 5
            ):
                raise ValueError("Rating must be an integer between 1 and 5.")

        required_values = {
            "recommendation_id": recommendation_id,
            "book_id": book_id,
            "model_version": model_version,
        }

        if any(
            not isinstance(value, str) or not value.strip()
            for value in required_values.values()
        ):
            raise ValueError("Required feedback fields cannot be empty.")

        if session_id is not None:
            if not isinstance(session_id, str) or not session_id.strip():
                raise ValueError("Session ID cannot be empty.")

        event = {
            "event_id": str(uuid4()),
            "recommendation_id": recommendation_id,
            "book_id": book_id,
            "feedback_type": feedback_type,
            "rating": rating,
            "source": source,
            "model_version": model_version,
            "session_id": session_id,
            "created_at": datetime.now(UTC).isoformat(),
        }

        with self._connect() as connection:
            batch = connection.execute(
                """
                SELECT source, model_version
                FROM recommendation_batches
                WHERE recommendation_id = ?
                """,
                (recommendation_id,),
            ).fetchone()

            if batch is None:
                raise ValueError("Unknown recommendation ID.")

            if batch["source"] != source or batch["model_version"] != model_version:
                raise ValueError(
                    "Feedback metadata does not match recommendation batch."
                )

            recommended = connection.execute(
                """
                SELECT 1
                FROM recommendation_batch_books
                WHERE recommendation_id = ?
                AND book_id = ?
                """,
                (recommendation_id, book_id),
            ).fetchone()

            if recommended is None:
                raise ValueError("Book was not part of this recommendation batch.")

            connection.execute(
                """
                INSERT INTO feedback_events (
                    event_id,
                    recommendation_id,
                    book_id,
                    feedback_type,
                    rating,
                    source,
                    model_version,
                    session_id,
                    created_at
                )
                VALUES (
                    :event_id,
                    :recommendation_id,
                    :book_id,
                    :feedback_type,
                    :rating,
                    :source,
                    :model_version,
                    :session_id,
                    :created_at
                )
                """,
                event,
            )

        return event

    def get_feedback_events(self) -> list[dict]:
        """Retrieve all feedback events in chronological order."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    event_id,
                    recommendation_id,
                    book_id,
                    feedback_type,
                    rating,
                    source,
                    model_version,
                    session_id,
                    created_at
                FROM feedback_events
                ORDER BY created_at ASC, event_id ASC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    def get_processed_feedback_event_ids(self) -> set[str]:
        """Retrieve IDs of feedback events already processed."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT event_id
                FROM processed_feedback_events
                """
            ).fetchall()

        return {row["event_id"] for row in rows}

    def mark_feedback_events_processed(
        self,
        event_ids: list[str],
        training_run_id: str,
    ) -> int:
        """Mark feedback events as consumed by a successful training run."""

        if not isinstance(training_run_id, str) or not training_run_id.strip():
            raise ValueError("Training run ID cannot be empty.")

        if not isinstance(event_ids, list):
            raise ValueError("Event IDs must be provided as a list.")

        if any(
            not isinstance(event_id, str) or not event_id.strip()
            for event_id in event_ids
        ):
            raise ValueError("Event IDs cannot be empty.")

        if len(set(event_ids)) != len(event_ids):
            raise ValueError("Duplicate event IDs are not allowed.")

        if not event_ids:
            return 0

        processed_at = datetime.now(UTC).isoformat()

        with self._connect() as connection:
            for event_id in event_ids:
                exists = connection.execute(
                    """
                    SELECT 1
                    FROM feedback_events
                    WHERE event_id = ?
                    """,
                    (event_id,),
                ).fetchone()

                if exists is None:
                    raise ValueError(f"Unknown feedback event ID: {event_id}")

            before = connection.total_changes

            connection.executemany(
                """
                INSERT OR IGNORE INTO processed_feedback_events (
                    event_id,
                    training_run_id,
                    processed_at
                )
                VALUES (?, ?, ?)
                """,
                [(event_id, training_run_id, processed_at) for event_id in event_ids],
            )

            inserted = connection.total_changes - before

        return inserted

    def get_feedback_summary(self) -> dict:
        """Return aggregate feedback statistics without exposing individual events."""

        with self._connect() as connection:
            total = connection.execute(
                "SELECT COUNT(*) FROM feedback_events"
            ).fetchone()[0]

            by_type = connection.execute(
                """
                SELECT feedback_type, COUNT(*) AS count
                FROM feedback_events
                GROUP BY feedback_type
                """
            ).fetchall()

            by_source = connection.execute(
                """
                SELECT source, COUNT(*) AS count
                FROM feedback_events
                GROUP BY source
                """
            ).fetchall()

            by_model_version = connection.execute(
                """
                SELECT model_version, COUNT(*) AS count
                FROM feedback_events
                GROUP BY model_version
                """
            ).fetchall()

            by_day = connection.execute(
                """
                SELECT
                    substr(created_at, 1, 10) AS day,
                    COUNT(*) AS count
                FROM feedback_events
                GROUP BY substr(created_at, 1, 10)
                ORDER BY day ASC
                """
            ).fetchall()

            by_day_type = connection.execute(
                """
                    SELECT
                        substr(created_at, 1, 10) AS day,
                        feedback_type,
                        COUNT(*) AS count
                    FROM feedback_events
                    GROUP BY substr(created_at, 1, 10), feedback_type
                    ORDER BY day ASC
                    """
            ).fetchall()

            average_rating = connection.execute(
                """
                SELECT AVG(rating)
                FROM feedback_events
                WHERE rating IS NOT NULL
                """
            ).fetchone()[0]

        return {
            "total_feedback": total,
            "by_type": {row["feedback_type"]: row["count"] for row in by_type},
            "by_source": {row["source"]: row["count"] for row in by_source},
            "by_model_version": {
                row["model_version"]: row["count"] for row in by_model_version
            },
            "average_rating": (
                round(average_rating, 2) if average_rating is not None else None
            ),
            "by_day": {row["day"]: row["count"] for row in by_day},
            "by_day_type": {
                row["day"]: {
                    **{
                        item["feedback_type"]: item["count"]
                        for item in by_day_type
                        if item["day"] == row["day"]
                    }
                }
                for row in by_day
            },
        }

    def get_user_feedback_events(
        self,
        user_id: int | str,
    ) -> list[dict]:
        """Retrieve preference feedback belonging to one user."""

        if user_id is None or not str(user_id).strip():
            raise ValueError("User ID cannot be empty.")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    batches.user_id AS user_id,
                    events.event_id,
                    events.recommendation_id,
                    events.book_id,
                    events.feedback_type,
                    events.rating,
                    events.source,
                    events.model_version,
                    events.session_id,
                    events.created_at
                FROM feedback_events AS events
                JOIN recommendation_batches AS batches
                    ON events.recommendation_id =
                       batches.recommendation_id
                WHERE batches.user_id = ?
                  AND events.feedback_type IN (
                      'like',
                      'dislike',
                      'not_interested'
                  ) AND events.source IN ('hybrid', 'cold_start')
                ORDER BY events.created_at ASC
                """,
                (str(user_id).strip(),),
            ).fetchall()

        return [dict(row) for row in rows]

    def get_user_storygraph_feedback_events(
        self,
        user_id: int | str,
    ) -> list[dict]:
        """Retrieve StoryGraph feedback belonging to one user."""

        if user_id is None or not str(user_id).strip():
            raise ValueError("User ID cannot be empty.")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    batches.user_id AS user_id,
                    events.event_id,
                    events.recommendation_id,
                    events.book_id,
                    events.feedback_type,
                    events.rating,
                    events.source,
                    events.model_version,
                    events.session_id,
                    events.created_at
                FROM feedback_events AS events
                JOIN recommendation_batches AS batches
                    ON events.recommendation_id =
                    batches.recommendation_id
                WHERE batches.user_id = ?
                AND events.source = 'storygraph'
                AND events.feedback_type IN (
                    'like',
                    'dislike',
                    'not_interested'
                )
                ORDER BY events.created_at ASC
                """,
                (str(user_id).strip(),),
            ).fetchall()

        return [dict(row) for row in rows]

    def _migrate_storygraph_source(self, connection):
        """Allow StoryGraph as a recommendation and feedback source."""

        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute("BEGIN")

        try:
            connection.execute("""
                CREATE TABLE recommendation_batches_new (
                    recommendation_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    source TEXT NOT NULL
                        CHECK (
                            source IN ('hybrid', 'cold_start', 'storygraph')
                        ),
                    model_version TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                INSERT INTO recommendation_batches_new
                SELECT recommendation_id, user_id, source,
                       model_version, created_at
                FROM recommendation_batches
            """)

            connection.execute("""
                CREATE TABLE feedback_events_new (
                    event_id TEXT PRIMARY KEY,
                    recommendation_id TEXT NOT NULL,
                    book_id TEXT NOT NULL,
                    feedback_type TEXT NOT NULL
                        CHECK (
                            feedback_type IN (
                                'like', 'dislike', 'read', 'not_interested'
                            )
                        ),
                    rating INTEGER
                        CHECK (rating IS NULL OR rating BETWEEN 1 AND 5),
                    source TEXT NOT NULL
                        CHECK (
                            source IN ('hybrid', 'cold_start', 'storygraph')
                        ),
                    model_version TEXT NOT NULL,
                    session_id TEXT,
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                INSERT INTO feedback_events_new
                SELECT * FROM feedback_events
            """)

            connection.execute("DROP TABLE feedback_events")
            connection.execute("DROP TABLE recommendation_batches")

            connection.execute("""
                ALTER TABLE recommendation_batches_new
                RENAME TO recommendation_batches
            """)

            connection.execute("""
                ALTER TABLE feedback_events_new
                RENAME TO feedback_events
            """)

            connection.execute("""
                CREATE INDEX idx_feedback_recommendation
                ON feedback_events(recommendation_id)
            """)

            connection.execute("""
                CREATE INDEX idx_feedback_created_at
                ON feedback_events(created_at)
            """)

            connection.execute("COMMIT")

        except Exception:
            connection.execute("ROLLBACK")
            raise

        finally:
            connection.execute("PRAGMA foreign_keys = ON")
