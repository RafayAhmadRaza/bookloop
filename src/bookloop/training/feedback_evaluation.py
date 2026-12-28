
import pandas as pd


PREFERENCE_LABELS = {
    "like": 1,
    "dislike": -1,
    "not_interested": -1,
}

FEEDBACK_TYPES = {*PREFERENCE_LABELS, "read"}

BREAKDOWN_COLUMNS = [
    "source",
    "model_version",
    "total_events",
    "preference_events",
    "read_events",
    "positive_events",
    "negative_events",
    "matched_preference_events",
    "unmatched_preference_events",
    "positive_rate",
    "negative_rate",
    "catalogue_coverage",
]


def evaluate_feedback(
    feedback_events: list[dict],
    book_ids,
) -> dict:
    """Evaluate explicit feedback against the recommendation catalogue."""

    if not feedback_events:
        feedback = pd.DataFrame()
    else:
        feedback = pd.DataFrame(feedback_events)

        required_columns = {
            "book_id",
            "feedback_type",
            "source",
            "model_version",
        }

        missing = required_columns - set(feedback.columns)

        if missing:
            raise ValueError(
                f"Missing required feedback columns: {sorted(missing)}"
            )

        if not feedback["feedback_type"].isin(FEEDBACK_TYPES).all():
            raise ValueError("Feedback contains unsupported feedback types.")

    catalogue_ids = {
        str(book_id).strip()
        for book_id in book_ids
    }

    def summarize(events: pd.DataFrame) -> dict:
        preference = events[
            events["feedback_type"].isin(PREFERENCE_LABELS)
        ]

        positive = int(
            (preference["feedback_type"] == "like").sum()
        )

        negative = int(
            preference["feedback_type"].isin(
                ["dislike", "not_interested"]
            ).sum()
        )

        matched = int(
            preference["book_id"].astype(str).str.strip()
            .isin(catalogue_ids).sum()
        )

        preference_count = len(preference)

        return {
            "total_events": len(events),
            "preference_events": preference_count,
            "read_events": int(
                (events["feedback_type"] == "read").sum()
            ),
            "positive_events": positive,
            "negative_events": negative,
            "matched_preference_events": matched,
            "unmatched_preference_events": (
                preference_count - matched
            ),
            "positive_rate": (
                positive / preference_count
                if preference_count else 0.0
            ),
            "negative_rate": (
                negative / preference_count
                if preference_count else 0.0
            ),
            "catalogue_coverage": (
                matched / preference_count
                if preference_count else 0.0
            ),
        }

    if feedback.empty:
        return {
            "overall": summarize(
                pd.DataFrame(columns=[
                    "book_id",
                    "feedback_type",
                    "source",
                    "model_version",
                ])
            ),
            "by_model": pd.DataFrame(columns=BREAKDOWN_COLUMNS),
        }

    overall = summarize(feedback)

    breakdown = []

    for (source, model_version), group in feedback.groupby(
        ["source", "model_version"],
        sort=True,
    ):
        breakdown.append({
            "source": source,
            "model_version": model_version,
            **summarize(group),
        })

    return {
        "overall": overall,
        "by_model": pd.DataFrame(
            breakdown,
            columns=BREAKDOWN_COLUMNS,
        ),
    }
