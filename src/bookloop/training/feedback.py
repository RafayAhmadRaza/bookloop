from bookloop.data.feedback import FeedbackStore
import pandas as pd


FEEDBACK_LABELS = {
    "like": 1,
    "dislike": -1,
    "not_interested": -1,
}




def prepare_feedback_dataset(
    feedback_events: list[dict],
) -> pd.DataFrame:
    """Convert feedback events into training-ready preference records."""

    columns = [
        "book_id",
        "feedback_type",
        "rating",
        "preference",
        "source",
        "model_version",
        "created_at",
    ]

    if not feedback_events:
        return pd.DataFrame(columns=columns)

    feedback = pd.DataFrame(feedback_events)

    feedback = feedback[
        feedback["feedback_type"].isin(FEEDBACK_LABELS)
    ].copy()

    feedback["preference"] = (
        feedback["feedback_type"].map(FEEDBACK_LABELS).astype("int8")
    )

    return feedback[columns].reset_index(drop=True)


def prepare_feedback_training_dataset(
    feedback_events: list[dict],
) -> pd.DataFrame:
    """Prepare unprocessed preference events for feedback-driven training."""

    columns = [
        "event_id",
        "book_id",
        "feedback_type",
        "rating",
        "preference",
        "source",
        "model_version",
        "created_at",
    ]

    if not feedback_events:
        return pd.DataFrame(columns=columns)

    feedback = pd.DataFrame(feedback_events)

    required_columns = set(columns) - {"preference"}
    missing_columns = required_columns - set(feedback.columns)

    if missing_columns:
        raise ValueError(
            f"Feedback events are missing columns: {sorted(missing_columns)}"
        )

    # Only explicit preference feedback is used for training.
    feedback = feedback[
        feedback["feedback_type"].isin(FEEDBACK_LABELS)
    ].copy()

    if feedback.empty:
        return pd.DataFrame(columns=columns)

    feedback["preference"] = (
        feedback["feedback_type"]
        .map(FEEDBACK_LABELS)
        .astype("int8")
    )

    feedback = feedback[columns].reset_index(drop=True)

    if (
        feedback["event_id"].isna().any()
        or feedback["event_id"].str.strip().eq("").any()
        or feedback["event_id"].duplicated().any()
    ):
        raise ValueError(
            "Feedback event IDs must be non-empty and unique."
        )

    return validate_feedback_dataset(feedback)


def validate_feedback_dataset(
    feedback: pd.DataFrame,
) -> pd.DataFrame:
    """Validate prepared feedback records before training."""

    required_columns = [
        "book_id",
        "feedback_type",
        "preference",
        "source",
        "model_version",
        "created_at",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in feedback.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if feedback["book_id"].isna().any():
        raise ValueError("Feedback contains missing book IDs.")

    if feedback["book_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Feedback contains empty book IDs.")

    if not feedback["feedback_type"].isin(FEEDBACK_LABELS).all():
        raise ValueError("Feedback contains unsupported feedback types.")

    if not feedback["preference"].isin([-1, 1]).all():
        raise ValueError("Preference labels must be -1 or 1.")

    if feedback["source"].isna().any() or not feedback["source"].isin(
        ["hybrid", "cold_start"]
    ).all():
        raise ValueError("Feedback contains invalid sources.")

    if feedback["model_version"].isna().any() or feedback[
        "model_version"
    ].astype(str).str.strip().eq("").any():
        raise ValueError("Feedback contains invalid model versions.")

    if feedback["created_at"].isna().any():
        raise ValueError("Feedback contains missing timestamps.")

    return feedback.reset_index(drop=True)




def load_feedback_dataset(
    feedback_store: FeedbackStore,
) -> pd.DataFrame:
    """Retrieve stored feedback and prepare the training dataset."""

    events = feedback_store.get_feedback_events()

    feedback = prepare_feedback_dataset(events)

    return validate_feedback_dataset(feedback)