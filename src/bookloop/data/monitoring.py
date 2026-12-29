from datetime import datetime, timezone, timedelta
from collections import Counter
from statistics import median
from pathlib import Path
import math
import sqlite3


class MonitoringStore:
    """Persist privacy-conscious API request metrics in SQLite."""

    def __init__(
        self,
        db_path: str | Path = "artifacts/monitoring/monitoring.sqlite3",
    ):
        self.db_path = Path(db_path)
        self.initialize()

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self):
        """Create monitoring tables if they do not exist."""

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS request_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    method TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    duration_ms REAL NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_request_events_created_at
                ON request_events(created_at)
                """
            )

    def record_request(
        self,
        method: str,
        endpoint: str,
        status_code: int,
        duration_ms: float,
    ) -> None:
        """Record one API request without storing user-specific data."""

        if not isinstance(method, str) or not method.strip():
            raise ValueError("HTTP method cannot be empty.")

        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("Endpoint cannot be empty.")

        if (
            isinstance(status_code, bool)
            or not isinstance(status_code, int)
            or not 100 <= status_code <= 599
        ):
            raise ValueError("Invalid HTTP status code.")

        if (
            isinstance(duration_ms, bool)
            or not isinstance(duration_ms, (int, float))
            or not math.isfinite(duration_ms)
            or duration_ms < 0
        ):
            raise ValueError("Duration must be a finite, non-negative number.")

        event = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "method": method.upper(),
            "endpoint": endpoint,
            "status_code": status_code,
            "duration_ms": float(duration_ms),
        }

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO request_events (
                    created_at,
                    method,
                    endpoint,
                    status_code,
                    duration_ms
                )
                VALUES (
                    :created_at,
                    :method,
                    :endpoint,
                    :status_code,
                    :duration_ms
                )
                """,
                event,
            )

    def get_request_events(self) -> list[dict]:
        """Retrieve recorded request metrics in chronological order."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    created_at,
                    method,
                    endpoint,
                    status_code,
                    duration_ms
                FROM request_events
                ORDER BY created_at ASC, event_id ASC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    def get_request_summary(self) -> dict:
        """Return aggregate request and latency metrics."""

        events = self.get_request_events()

        if not events:
            return {
                "total_requests": 0,
                "successful_requests": 0,
                "client_errors": 0,
                "server_errors": 0,
                "error_rate": 0.0,
                "latency_ms": {
                    "average": 0.0,
                    "median": 0.0,
                    "p95": 0.0,
                },
                "by_endpoint": {},
                "by_method": {},
                "by_status_code": {},
                "by_day":{},
                "daily_metrics": {},
            }

        statuses = [event["status_code"] for event in events]
        durations = sorted(
            event["duration_ms"] for event in events
        )

        total = len(events)
        client_errors = sum(400 <= status < 500 for status in statuses)
        server_errors = sum(500 <= status < 600 for status in statuses)

        endpoint_counts = Counter(
            event["endpoint"] for event in events
        )
        method_counts = Counter(
            event["method"] for event in events
        )
        status_counts = Counter(
            str(event["status_code"]) for event in events
        )

        p95_index = max(
            0,
            math.ceil(0.95 * len(durations)) - 1,
        )

        daily_metrics = {}

        for event in events:
            day = event["created_at"][:10]

            if day not in daily_metrics:
                daily_metrics[day] = {
                    "total_requests": 0,
                    "errors": 0,
                    "total_latency_ms": 0.0,
                }

            daily_metrics[day]["total_requests"] += 1
            daily_metrics[day]["errors"] += int(
                event["status_code"] >= 400
            )
            daily_metrics[day]["total_latency_ms"] += event["duration_ms"]

        for metrics in daily_metrics.values():
            day_total = metrics["total_requests"]

            metrics["error_rate"] = round(
                metrics["errors"] / day_total,
                4,
            )
            metrics["average_latency_ms"] = round(
                metrics["total_latency_ms"] / day_total,
                2,
            )
        del metrics["total_latency_ms"]

        return {
            "total_requests": total,
            "successful_requests": sum(
                200 <= status < 400 for status in statuses
            ),
            "client_errors": client_errors,
            "server_errors": server_errors,
            "error_rate": round(
                (client_errors + server_errors) / total,
                4,
            ),
            "latency_ms": {
                "average": round(sum(durations) / total, 2),
                "median": round(median(durations), 2),
                "p95": round(durations[p95_index], 2),
            },
            "by_endpoint": dict(endpoint_counts),
            "by_method": dict(method_counts),
            "by_status_code": dict(status_counts),
            "by_day": {
                day: metrics["total_requests"]
                for day, metrics in daily_metrics.items()
            },
            "daily_metrics": daily_metrics,
        }

    def get_monitoring_report(self, feedback_store) -> dict:
        """Combine request and feedback summaries without merging their storage."""

        return {
            "requests": self.get_request_summary(),
            "feedback": feedback_store.get_feedback_summary(),
        }
    def detect_behavior_changes(
        self,
        feedback_store,
        reference_date=None,
    ) -> dict:
        """Compare the latest seven days with the preceding seven days."""

        if reference_date is None:
            reference_date = datetime.now(timezone.utc).date()

        if isinstance(reference_date, datetime):
            reference_date = reference_date.date()

        current_start = reference_date - timedelta(days=6)
        baseline_start = reference_date - timedelta(days=13)
        current_end = reference_date + timedelta(days=1)

        def in_period(day, start, end):
            return start.isoformat() <= day < end.isoformat()

        request_summary = self.get_request_summary()
        feedback_summary = feedback_store.get_feedback_summary()

        request_days = request_summary["daily_metrics"]
        feedback_days = feedback_summary["by_day"]
        feedback_types = feedback_summary["by_day_type"]

        def request_period(start, end):
            days = [
                metrics
                for day, metrics in request_days.items()
                if in_period(day, start, end)
            ]

            total = sum(day["total_requests"] for day in days)
            errors = sum(day["errors"] for day in days)
            latency_total = sum(
                day["average_latency_ms"] * day["total_requests"]
                for day in days
            )

            return {
                "requests": total,
                "error_rate": round(errors / total, 4) if total else None,
                "average_latency_ms": (
                    round(latency_total / total, 2) if total else None
                ),
            }

        def feedback_period(start, end):
            days = {
                day: count
                for day, count in feedback_days.items()
                if in_period(day, start, end)
            }

            total = sum(days.values())
            type_counts = Counter()

            for day, counts in feedback_types.items():
                if in_period(day, start, end):
                    type_counts.update(counts)

            return {
                "total_feedback": total,
                "by_type": dict(type_counts),
            }

        current_requests = request_period(current_start, current_end)
        baseline_requests = request_period(baseline_start, current_start)

        current_feedback = feedback_period(current_start, current_end)
        baseline_feedback = feedback_period(baseline_start, current_start)

        changes = []

        def compare_volume(name, current, baseline):
            if baseline == 0:
                if current > 0:
                    changes.append({
                        "metric": name,
                        "change": "increased_from_zero",
                        "current": current,
                        "baseline": baseline,
                    })
                return

            change = (current - baseline) / baseline

            if abs(change) >= 0.5:
                changes.append({
                    "metric": name,
                    "change": "increased" if change > 0 else "decreased",
                    "change_percent": round(change * 100, 2),
                    "current": current,
                    "baseline": baseline,
                })

        if baseline_requests["requests"] >= 10:
            compare_volume(
                "request_volume",
                current_requests["requests"],
                baseline_requests["requests"],
            )

        if baseline_feedback["total_feedback"] >= 5:
            compare_volume(
                "feedback_volume",
                current_feedback["total_feedback"],
                baseline_feedback["total_feedback"],
            )
        
                # Detect meaningful increases in API error rate.
        if (
            current_requests["requests"] >= 10
            and baseline_requests["requests"] >= 10
            and current_requests["error_rate"] is not None
            and baseline_requests["error_rate"] is not None
            and current_requests["error_rate"]
            - baseline_requests["error_rate"] >= 0.05
        ):
            changes.append({
                "metric": "error_rate",
                "change": "increased",
                "current": current_requests["error_rate"],
                "baseline": baseline_requests["error_rate"],
            })

        # Detect significant increases in average API latency.
        if (
            current_requests["requests"] >= 10
            and baseline_requests["requests"] >= 10
            and current_requests["average_latency_ms"] is not None
            and baseline_requests["average_latency_ms"] is not None
            and baseline_requests["average_latency_ms"] > 0
            and current_requests["average_latency_ms"]
            >= baseline_requests["average_latency_ms"] * 1.5
        ):
            changes.append({
                "metric": "average_latency_ms",
                "change": "increased",
                "current": current_requests["average_latency_ms"],
                "baseline": baseline_requests["average_latency_ms"],
            })

        # Compare feedback types only when both periods have enough data.
        if (
            current_feedback["total_feedback"] >= 5
            and baseline_feedback["total_feedback"] >= 5
        ):
            all_types = (
                set(current_feedback["by_type"])
                | set(baseline_feedback["by_type"])
            )

            for feedback_type in all_types:
                current_count = current_feedback["by_type"].get(
                    feedback_type, 0
                )
                baseline_count = baseline_feedback["by_type"].get(
                    feedback_type, 0
                )

                if baseline_count == 0 and current_count > 0:
                    changes.append({
                        "metric": f"feedback_type:{feedback_type}",
                        "change": "increased_from_zero",
                        "current": current_count,
                        "baseline": baseline_count,
                    })
                elif baseline_count > 0:
                    change = (
                        current_count - baseline_count
                    ) / baseline_count

                    if abs(change) >= 0.5:
                        changes.append({
                            "metric": f"feedback_type:{feedback_type}",
                            "change": (
                                "increased" if change > 0 else "decreased"
                            ),
                            "change_percent": round(change * 100, 2),
                            "current": current_count,
                            "baseline": baseline_count,
                        })

        return {
            "periods": {
                "baseline": {
                    "start": baseline_start.isoformat(),
                    "end": (
                        current_start - timedelta(days=1)
                    ).isoformat(),
                },
                "current": {
                    "start": current_start.isoformat(),
                    "end": reference_date.isoformat(),
                },
            },
            "current": {
                "requests": current_requests,
                "feedback": current_feedback,
            },
            "baseline": {
                "requests": baseline_requests,
                "feedback": baseline_feedback,
            },
            "changes_detected": len(changes),
            "changes": changes,
        }
    
    def get_monitoring_report(self, feedback_store) -> dict:
        """Combine request, feedback, and behaviour summaries."""
        return {
            "requests": self.get_request_summary(),
            "feedback": feedback_store.get_feedback_summary(),
            "behavior_changes": self.detect_behavior_changes(feedback_store),
        }