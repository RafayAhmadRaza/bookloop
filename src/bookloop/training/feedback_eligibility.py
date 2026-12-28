
PREFERENCE_TYPES = {
    "like": 1,
    "dislike": -1,
    "not_interested": -1,
}


def assess_feedback_eligibility(
    feedback_events: list[dict],
    processed_event_ids: set[str] | None = None,
    min_feedback: int = 100,
    min_positive: int = 20,
    min_negative: int = 20,
) -> dict:
    """Determine whether new feedback is sufficient for training."""

    if min_feedback < 1 or min_positive < 0 or min_negative < 0:
        raise ValueError("Invalid feedback eligibility thresholds.")

    processed_event_ids = processed_event_ids or set()

    eligible_events = [
        event
        for event in feedback_events
        if (
            event["feedback_type"] in PREFERENCE_TYPES
            and event["event_id"] not in processed_event_ids
        )
    ]

    positive_count = sum(
        event["feedback_type"] == "like"
        for event in eligible_events
    )

    negative_count = sum(
        event["feedback_type"] in {"dislike", "not_interested"}
        for event in eligible_events
    )

    total_count = len(eligible_events)

    reasons = []

    if total_count < min_feedback:
        reasons.append("Insufficient new feedback events.")

    if positive_count < min_positive:
        reasons.append("Insufficient positive feedback.")

    if negative_count < min_negative:
        reasons.append("Insufficient negative feedback.")

    return {
        "eligible": not reasons,
        "total_feedback": total_count,
        "positive_feedback": positive_count,
        "negative_feedback": negative_count,
        "processed_events_excluded": sum(
            event["event_id"] in processed_event_ids
            for event in feedback_events
            if event["feedback_type"] in PREFERENCE_TYPES
        ),
        "reasons": reasons,
        "eligible_events": eligible_events,
    }
