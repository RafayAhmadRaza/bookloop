import sqlite3
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bookloop.api.main import app, lifespan
from bookloop.data.feedback import FeedbackStore
from bookloop.data.reading_history import ReadingHistoryStore


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def restore_app_state(client):
    original_state = {
        "recommender": app.state.recommender,
        "goodbooks_v2": app.state.goodbooks_v2,
        "storygraph_store": app.state.storygraph_store,
        "feedback_store": app.state.feedback_store,
        "monitoring_store": app.state.monitoring_store,
        "reading_history_store": app.state.reading_history_store,
    }

    yield

    for key, value in original_state.items():
        setattr(app.state, key, value)


@pytest.fixture
def isolated_feedback_store(tmp_path, monkeypatch):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    monkeypatch.setattr(app.state, "feedback_store", store)
    return store


@pytest.fixture
def isolated_reading_history_store(tmp_path, monkeypatch):
    store = ReadingHistoryStore(tmp_path / "reading_history.sqlite3")
    monkeypatch.setattr(
        app.state,
        "reading_history_store",
        store,
    )
    return store


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "name": "BookLoop API",
        "version": "0.2.0",
        "status": "running",
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["recommender_loaded"] is True
    assert data["goodbooks_v2_loaded"] is True
    assert data["storygraph_store_loaded"] is True
    assert data["feedback_scoring_enabled"] is False
    assert data["feedback_weight"] == 0.0


def test_recommendations_endpoint(client):
    response = client.get("/recommendations/1")

    assert response.status_code == 200

    data = response.json()

    assert data["user_id"] == 1
    assert data["count"] == 10
    assert len(data["recommendations"]) == 10

    first_book = data["recommendations"][0]
    assert isinstance(first_book["title"], str)
    assert first_book["title"]


def test_recommendations_create_feedback_batch(
    client,
    isolated_feedback_store,
):
    response = client.get("/recommendations/1")

    assert response.status_code == 200

    data = response.json()
    recommendation_id = data["recommendation_id"]

    assert recommendation_id is not None
    assert data["count"] == 10

    for book in data["recommendations"]:
        assert isolated_feedback_store.was_recommended(
            recommendation_id,
            str(book["id"]),
        )


def test_custom_top_n(client):
    response = client.get("/recommendations/1?top_n=15")

    assert response.status_code == 200
    assert response.json()["count"] == 15


def test_unknown_user(client):
    response = client.get("/recommendations/999999999")

    assert response.status_code == 404
    assert "Unknown user ID" in response.json()["detail"]


@pytest.mark.parametrize("top_n", [0, -1, 101])
def test_invalid_top_n(client, top_n):
    response = client.get(f"/recommendations/1?top_n={top_n}")

    assert response.status_code == 422


def test_cold_start_endpoint(client):

    response = client.post(
        "/recommendations/cold-start",
        json={
            "preferences": ["fantasy", "mystery", "science-fiction"],
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["preferences"] == [
        "fantasy",
        "mystery",
        "science-fiction",
    ]
    assert data["count"] == 10
    assert len(data["recommendations"]) == 10

    first_book = data["recommendations"][0]

    assert "title" in first_book
    assert "authors" in first_book
    assert "score" in first_book


def test_cold_start_custom_top_n(client):
    response = client.post(
        "/recommendations/cold-start",
        json={
            "preferences": ["fantasy"],
            "top_n": 5,
        },
    )

    assert response.status_code == 200
    assert response.json()["count"] == 5


def test_cold_start_empty_preferences(client):
    response = client.post(
        "/recommendations/cold-start",
        json={"preferences": []},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("top_n", [0, -1, 101])
def test_cold_start_invalid_top_n(client, top_n):
    response = client.post(
        "/recommendations/cold-start",
        json={
            "preferences": ["fantasy"],
            "top_n": top_n,
        },
    )

    assert response.status_code == 422


def test_cold_start_unknown_preference(client):
    response = client.post(
        "/recommendations/cold-start",
        json={
            "preferences": ["not-a-real-genre"],
        },
    )

    assert response.status_code == 422


def test_cold_start_unavailable_recommender(client, monkeypatch):
    monkeypatch.setattr(app.state, "goodbooks_v2", None)

    response = client.post(
        "/recommendations/cold-start",
        json={"preferences": ["fantasy"]},
    )

    assert response.status_code == 503


def test_cold_start_handles_missing_metadata(
    client, monkeypatch, isolated_feedback_store
):
    class FakeRecommender:
        def recommend_from_preferences(
            self,
            selected_preferences,
            top_n,
        ):
            return pd.DataFrame(
                [
                    {
                        "title": "Test Book",
                        "authors": "Test Author",
                        "average_rating": float("nan"),
                        "score": 0.95,
                    }
                ]
            )

    monkeypatch.setattr(
        app.state,
        "goodbooks_v2",
        FakeRecommender(),
        raising=False,
    )

    response = client.post(
        "/recommendations/cold-start",
        json={"preferences": ["fantasy"]},
    )

    assert response.json()["recommendation_id"] is None

    with sqlite3.connect(isolated_feedback_store.db_path) as connection:
        batch_count = connection.execute(
            "SELECT COUNT(*) FROM recommendation_batches"
        ).fetchone()[0]

    assert batch_count == 0


def test_storygraph_upload_endpoint(client):
    csv_content = (
        "Title,Authors,ISBN/UID,Read Status,Star Rating\n"
        '"The Hunger Games","Suzanne Collins",,read,5\n'
    )

    response = client.post(
        "/recommendations/storygraph/upload",
        data={"user_id": "test-user"},
        files={
            "file": (
                "storygraph.csv",
                csv_content.encode(),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    upload = data["upload"]

    assert upload["total_books"] == 1
    assert upload["matched_books"] == 1
    assert upload["unmatched_books"] == 0
    assert upload["match_status_counts"]["matched"] == 1

    assert data["count"] == 10
    assert len(data["recommendations"]) == 10


def test_cold_start_creates_feedback_batch(
    client,
    isolated_feedback_store,
):
    response = client.post(
        "/recommendations/cold-start",
        json={"preferences": ["fantasy"]},
    )

    assert response.status_code == 200

    data = response.json()
    recommendation_id = data["recommendation_id"]

    assert recommendation_id is not None
    assert data["count"] == 10

    for book in data["recommendations"]:
        assert isolated_feedback_store.was_recommended(
            recommendation_id,
            str(book["book_id"]),
        )


def test_submit_feedback(client, isolated_feedback_store):
    recommendations_response = client.get("/recommendations/1")
    assert recommendations_response.status_code == 200

    recommendations = recommendations_response.json()
    recommendation_id = recommendations["recommendation_id"]
    book_id = recommendations["recommendations"][0]["id"]

    response = client.post(
        "/feedback",
        json={
            "recommendation_id": recommendation_id,
            "book_id": str(book_id),
            "feedback_type": "like",
            "rating": 5,
        },
    )

    assert response.status_code == 201

    data = response.json()
    assert data["status"] == "accepted"
    assert data["feedback"]["recommendation_id"] == recommendation_id
    assert data["feedback"]["book_id"] == str(book_id)
    assert data["feedback"]["feedback_type"] == "like"
    assert data["feedback"]["rating"] == 5


def test_submit_feedback_unknown_recommendation(
    client,
    isolated_feedback_store,
):
    response = client.post(
        "/feedback",
        json={
            "recommendation_id": "nonexistent-batch",
            "book_id": "123",
            "feedback_type": "like",
        },
    )

    assert response.status_code == 404
    assert "Unknown recommendation ID" in response.json()["detail"]


def test_submit_feedback_for_unrecommended_book(
    client,
    isolated_feedback_store,
):
    recommendations_response = client.get("/recommendations/1")
    assert recommendations_response.status_code == 200

    recommendation_id = recommendations_response.json()["recommendation_id"]

    response = client.post(
        "/feedback",
        json={
            "recommendation_id": recommendation_id,
            "book_id": "not-recommended-123",
            "feedback_type": "like",
        },
    )

    assert response.status_code == 422
    assert "not part" in response.json()["detail"]


@pytest.mark.parametrize(
    "feedback_type",
    ["unknown", "", "READ"],
)
def test_submit_feedback_invalid_type(
    client,
    isolated_feedback_store,
    feedback_type,
):
    recommendations_response = client.get("/recommendations/1")
    assert recommendations_response.status_code == 200

    recommendation_id = recommendations_response.json()["recommendation_id"]
    book_id = recommendations_response.json()["recommendations"][0]["id"]

    response = client.post(
        "/feedback",
        json={
            "recommendation_id": recommendation_id,
            "book_id": str(book_id),
            "feedback_type": feedback_type,
        },
    )

    assert response.status_code == 422
    assert "feedback type" in response.json()["detail"]


@pytest.mark.parametrize("rating", [0, 6, -1, 4.5])
def test_submit_feedback_invalid_rating(
    client,
    isolated_feedback_store,
    rating,
):
    recommendations_response = client.get("/recommendations/1")
    assert recommendations_response.status_code == 200

    data = recommendations_response.json()

    response = client.post(
        "/feedback",
        json={
            "recommendation_id": data["recommendation_id"],
            "book_id": str(data["recommendations"][0]["id"]),
            "feedback_type": "like",
            "rating": rating,
        },
    )

    assert response.status_code == 422


def test_submit_feedback_unavailable_storage(client, monkeypatch):
    monkeypatch.setattr(app.state, "feedback_store", None)

    response = client.post(
        "/feedback",
        json={
            "recommendation_id": "batch-001",
            "book_id": "123",
            "feedback_type": "like",
        },
    )

    assert response.status_code == 503
    assert "Feedback storage is not available" in response.json()["detail"]


def test_lifespan_passes_feedback_configuration(monkeypatch):
    captured = {}

    class FakeRecommender:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.feedback_scores = [0.1]
            self.feedback_weight = kwargs["feedback_weight"]

    class FakeGoodbooks:
        pass

    class FakeFeedbackStore:
        def __init__(self, path):
            pass

    monkeypatch.setenv(
        "BOOKLOOP_FEEDBACK_SCORES_PATH",
        "temporary/feedback.csv",
    )
    monkeypatch.setenv(
        "BOOKLOOP_HYBRID_ARTIFACT_DIR",
        "artifacts/candidates/hybrid_serving_test/adapter",
    )
    monkeypatch.setenv("BOOKLOOP_CF_WEIGHT", "0.2")
    monkeypatch.setenv("BOOKLOOP_CONTENT_WEIGHT", "0.8")
    monkeypatch.setenv("BOOKLOOP_FEEDBACK_WEIGHT", "0.1")

    with (
        patch("bookloop.api.main.HybridRecommender", FakeRecommender),
        patch("bookloop.api.main.GoodbooksV2Recommender", FakeGoodbooks),
        patch("bookloop.api.main.FeedbackStore", FakeFeedbackStore),
        patch("bookloop.api.main.Path.is_file", return_value=False),
    ):

        async def run_lifespan():
            async with lifespan(app):
                assert app.state.recommender.feedback_weight == 0.1

        import asyncio

        asyncio.run(run_lifespan())

    assert captured == {
        "artifact_dir": "artifacts/candidates/hybrid_serving_test/adapter",
        "cf_weight": 0.2,
        "content_weight": 0.8,
        "feedback_scores_path": "temporary/feedback.csv",
        "feedback_weight": 0.1,
    }


def test_lifespan_loads_versioned_model_configuration(tmp_path, monkeypatch):
    import asyncio
    import json

    from bookloop.api.main import app, lifespan

    captured = {}

    class FakeRecommender:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeGoodbooks:
        pass

    class FakeFeedbackStore:
        def __init__(self, path):
            pass

    artifact_dir = tmp_path / "hybrid"
    artifact_dir.mkdir()

    (artifact_dir / "model_config.json").write_text(
        json.dumps(
            {
                "cf_weight": 0.3,
                "content_weight": 0.7,
                "feedback_weight": 0.05,
            }
        )
    )

    monkeypatch.setenv(
        "BOOKLOOP_HYBRID_ARTIFACT_DIR",
        str(artifact_dir),
    )
    monkeypatch.delenv("BOOKLOOP_CF_WEIGHT", raising=False)
    monkeypatch.delenv("BOOKLOOP_CONTENT_WEIGHT", raising=False)
    monkeypatch.delenv("BOOKLOOP_FEEDBACK_WEIGHT", raising=False)
    monkeypatch.delenv("BOOKLOOP_FEEDBACK_SCORES_PATH", raising=False)

    with (
        patch("bookloop.api.main.HybridRecommender", FakeRecommender),
        patch("bookloop.api.main.GoodbooksV2Recommender", FakeGoodbooks),
        patch("bookloop.api.main.FeedbackStore", FakeFeedbackStore),
        patch("bookloop.api.main.StoryGraphProfile"),
    ):

        async def run_lifespan():
            async with lifespan(app):
                pass

        asyncio.run(run_lifespan())

    assert captured == {
        "artifact_dir": str(artifact_dir),
        "cf_weight": 0.3,
        "content_weight": 0.7,
        "feedback_scores_path": None,
        "feedback_weight": 0.05,
    }


@pytest.mark.parametrize(
    ("config_content", "expected_error"),
    [
        ('{"cf_weight":', "Could not load model configuration"),
        (
            '{"cf_weight": 0.3, "content_weight": 0.7}',
            "Invalid model configuration",
        ),
        (
            '["not", "an", "object"]',
            "Invalid model configuration",
        ),
    ],
)
def test_lifespan_rejects_invalid_model_configuration(
    tmp_path, monkeypatch, config_content, expected_error
):
    import asyncio

    from bookloop.api.main import app, lifespan

    class FakeGoodbooks:
        pass

    class FakeFeedbackStore:
        def __init__(self, path):
            pass

    artifact_dir = tmp_path / "hybrid"
    artifact_dir.mkdir()

    (artifact_dir / "model_config.json").write_text(config_content)

    monkeypatch.setenv(
        "BOOKLOOP_HYBRID_ARTIFACT_DIR",
        str(artifact_dir),
    )
    monkeypatch.delenv("BOOKLOOP_CF_WEIGHT", raising=False)
    monkeypatch.delenv("BOOKLOOP_CONTENT_WEIGHT", raising=False)
    monkeypatch.delenv("BOOKLOOP_FEEDBACK_WEIGHT", raising=False)

    with (
        patch("bookloop.api.main.GoodbooksV2Recommender", FakeGoodbooks),
        patch("bookloop.api.main.FeedbackStore", FakeFeedbackStore),
        patch("bookloop.api.main.StoryGraphProfile"),
        pytest.raises(ValueError, match=expected_error),
    ):

        async def run_lifespan():
            async with lifespan(app):
                pass

        asyncio.run(run_lifespan())


@pytest.fixture
def isolated_monitoring_store(tmp_path, monkeypatch):
    from bookloop.data.monitoring import MonitoringStore

    store = MonitoringStore(tmp_path / "monitoring.sqlite3")
    monkeypatch.setattr(app.state, "monitoring_store", store)
    return store


def test_api_request_is_monitored(client, isolated_monitoring_store):
    response = client.get("/health")

    assert response.status_code == 200

    events = isolated_monitoring_store.get_request_events()

    assert len(events) == 1
    assert events[0]["method"] == "GET"
    assert events[0]["endpoint"] == "/health"
    assert events[0]["status_code"] == 200
    assert events[0]["duration_ms"] >= 0


def test_api_monitoring_uses_route_template(
    client, isolated_monitoring_store, isolated_reading_history_store
):
    response = client.get("/recommendations/1")

    assert response.status_code == 200

    events = isolated_monitoring_store.get_request_events()

    recommendation_events = [
        event for event in events if event["endpoint"] == "/recommendations/{user_id}"
    ]

    assert len(recommendation_events) == 1


def test_api_request_succeeds_when_monitoring_fails(
    client,
    isolated_monitoring_store,
    monkeypatch,
):
    def fail_recording(*args, **kwargs):
        raise OSError("Monitoring database unavailable")

    monkeypatch.setattr(
        isolated_monitoring_store,
        "record_request",
        fail_recording,
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_add_reading_history(
    client,
    isolated_reading_history_store,
):
    response = client.post(
        "/reading-history/1",
        json={
            "book_id": "book-123",
            "status": "read",
        },
    )

    assert response.status_code == 201

    entry = response.json()["entry"]
    assert entry["user_id"] == "1"
    assert entry["book_id"] == "book-123"
    assert entry["status"] == "read"
    assert entry["finished_at"] is not None


def test_update_reading_history(
    client,
    isolated_reading_history_store,
):
    client.post(
        "/reading-history/1",
        json={
            "book_id": "book-123",
            "status": "currently_reading",
        },
    )

    response = client.post(
        "/reading-history/1",
        json={
            "book_id": "book-123",
            "status": "read",
        },
    )

    assert response.status_code == 201
    assert response.json()["entry"]["status"] == "read"

    history = isolated_reading_history_store.get_history(1)
    assert len(history) == 1


def test_get_reading_history_with_status_filter(
    client,
    isolated_reading_history_store,
):
    client.post(
        "/reading-history/1",
        json={
            "book_id": "book-123",
            "status": "read",
        },
    )

    client.post(
        "/reading-history/1",
        json={
            "book_id": "book-456",
            "status": "currently_reading",
        },
    )

    response = client.get("/reading-history/1?status=read")

    assert response.status_code == 200

    data = response.json()
    assert data["count"] == 1
    assert data["history"][0]["book_id"] == "book-123"


def test_reading_history_user_isolation(
    client,
    isolated_reading_history_store,
):
    client.post(
        "/reading-history/1",
        json={
            "book_id": "private-book",
            "status": "read",
        },
    )

    response = client.get("/reading-history/2")

    assert response.status_code == 200
    assert response.json()["count"] == 0


def test_delete_reading_history(
    client,
    isolated_reading_history_store,
):
    client.post(
        "/reading-history/1",
        json={
            "book_id": "book-123",
            "status": "read",
        },
    )

    response = client.delete("/reading-history/1/book-123")

    assert response.status_code == 200
    assert response.json()["status"] == "deleted"

    missing = client.delete("/reading-history/1/book-123")

    assert missing.status_code == 404


def test_reading_history_does_not_create_feedback(
    client,
    isolated_reading_history_store,
    isolated_feedback_store,
):
    events_before = isolated_feedback_store.get_feedback_events()

    client.post(
        "/reading-history/1",
        json={
            "book_id": "book-123",
            "status": "read",
        },
    )

    client.post(
        "/reading-history/1",
        json={
            "book_id": "book-123",
            "status": "currently_reading",
        },
    )

    events_after = isolated_feedback_store.get_feedback_events()

    assert events_after == events_before
    assert events_after == []


@pytest.mark.parametrize(
    "reading_status",
    ["read", "currently_reading"],
)
def test_recommendations_exclude_reading_history(
    client,
    isolated_feedback_store,
    isolated_reading_history_store,
    reading_status,
):
    # Get a book that would normally be recommended.
    baseline_response = client.get("/recommendations/1")

    assert baseline_response.status_code == 200

    book_id = str(baseline_response.json()["recommendations"][0]["id"])

    # Add that book to the user's reading history.
    history_response = client.post(
        "/reading-history/1",
        json={
            "book_id": book_id,
            "status": reading_status,
        },
    )

    assert history_response.status_code == 201

    # Request recommendations again.
    response = client.get("/recommendations/1")

    assert response.status_code == 200

    recommended_ids = {str(book["id"]) for book in response.json()["recommendations"]}

    assert book_id not in recommended_ids


def test_reading_history_does_not_affect_other_users(
    client,
    isolated_feedback_store,
    isolated_reading_history_store,
):
    # Capture another user's recommendations first.
    baseline_response = client.get("/recommendations/2")
    assert baseline_response.status_code == 200

    baseline_ids = [
        str(book["id"]) for book in baseline_response.json()["recommendations"]
    ]

    # Add one of user 1's recommended books to user 1's history.
    user_one_response = client.get("/recommendations/1")
    assert user_one_response.status_code == 200

    book_id = str(user_one_response.json()["recommendations"][0]["id"])

    history_response = client.post(
        "/reading-history/1",
        json={
            "book_id": book_id,
            "status": "read",
        },
    )
    assert history_response.status_code == 201

    # User 2's recommendations should remain unchanged.
    after_response = client.get("/recommendations/2")
    assert after_response.status_code == 200

    after_ids = [str(book["id"]) for book in after_response.json()["recommendations"]]

    assert after_ids == baseline_ids


def test_recommendations_pass_only_requesting_users_feedback(
    client,
    isolated_feedback_store,
    monkeypatch,
):
    store = isolated_feedback_store

    user_1_batch = store.create_recommendation_batch(
        book_ids=["101"],
        source="hybrid",
        model_version="hybrid-v1",
        user_id=1,
    )
    user_2_batch = store.create_recommendation_batch(
        book_ids=["102"],
        source="hybrid",
        model_version="hybrid-v1",
        user_id=2,
    )

    store.add_feedback(
        recommendation_id=user_1_batch["recommendation_id"],
        book_id="101",
        feedback_type="like",
        source="hybrid",
        model_version="hybrid-v1",
    )
    store.add_feedback(
        recommendation_id=user_2_batch["recommendation_id"],
        book_id="102",
        feedback_type="dislike",
        source="hybrid",
        model_version="hybrid-v1",
    )

    received_feedback = {}
    recommender = app.state.recommender
    original_recommend = recommender.recommend

    def track_recommend(*args, **kwargs):
        received_feedback[kwargs["user_id"]] = kwargs["feedback_events"]
        return original_recommend(*args, **kwargs)

    monkeypatch.setattr(recommender, "recommend", track_recommend)

    response_1 = client.get("/recommendations/1")
    response_2 = client.get("/recommendations/2")

    assert response_1.status_code == 200
    assert response_2.status_code == 200

    assert [event["feedback_type"] for event in received_feedback[1]] == ["like"]

    assert [event["feedback_type"] for event in received_feedback[2]] == ["dislike"]

    assert received_feedback[1][0]["book_id"] == "101"
    assert received_feedback[2][0]["book_id"] == "102"


def test_recommendations_fall_back_with_insufficient_feedback(
    client,
    isolated_feedback_store,
    monkeypatch,
):
    store = isolated_feedback_store

    batch = store.create_recommendation_batch(
        book_ids=["101"],
        source="hybrid",
        model_version="hybrid-v1",
        user_id=1,
    )

    store.add_feedback(
        recommendation_id=batch["recommendation_id"],
        book_id="101",
        feedback_type="like",
        source="hybrid",
        model_version="hybrid-v1",
    )

    recommender = app.state.recommender

    baseline = recommender.recommend(
        user_id=1,
        top_n=10,
        exclude_book_ids=set(),
        feedback_events=[],
    )

    response = client.get("/recommendations/1")

    assert response.status_code == 200

    actual = pd.DataFrame(response.json()["recommendations"])

    assert actual["id"].tolist() == baseline["id"].tolist()
    assert actual["score"].tolist() == pytest.approx(baseline["score"].tolist())


def test_storygraph_recommendations_create_feedback_batch(
    client,
    isolated_feedback_store,
    monkeypatch,
):
    class FakeProfile:
        def __init__(self, recommender, mapping, feedback_events=None):
            self.feedback_events = feedback_events

        def recommend(self, top_n):
            return pd.DataFrame(
                [
                    {
                        "book_id": 123,
                        "private_book_id": None,
                        "source": "goodbooks",
                        "title": "Shared Book",
                        "authors": "Shared Author",
                        "score": 0.9,
                    },
                    {
                        "book_id": None,
                        "private_book_id": "storygraph:42",
                        "source": "storygraph",
                        "title": "Private Book",
                        "authors": "Private Author",
                        "score": 0.8,
                    },
                ]
            )

    monkeypatch.setattr(
        app.state.storygraph_store,
        "get_user_mapping",
        lambda user_id: pd.DataFrame([{"storygraph_title": "Test"}]),
    )
    monkeypatch.setattr(
        "bookloop.api.main.StoryGraphProfile",
        FakeProfile,
    )

    response = client.post(
        "/recommendations/storygraph",
        json={"user_id": "test-user", "top_n": 10},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["user_id"] == "test-user"
    assert data["count"] == 2
    assert data["recommendation_id"] is not None

    recommendation_id = data["recommendation_id"]

    assert isolated_feedback_store.was_recommended(
        recommendation_id,
        "123",
    )
    assert isolated_feedback_store.was_recommended(
        recommendation_id,
        "storygraph:42",
    )

    with sqlite3.connect(isolated_feedback_store.db_path) as connection:
        batch = connection.execute(
            """
            SELECT source, user_id, model_version
            FROM recommendation_batches
            WHERE recommendation_id = ?
            """,
            (recommendation_id,),
        ).fetchone()

    assert batch == (
        "storygraph",
        "test-user",
        "storygraph-profile-v1",
    )


def test_storygraph_recommendations_pass_user_feedback(
    client,
    isolated_feedback_store,
    monkeypatch,
):
    expected_feedback = [
        {
            "book_id": "123",
            "feedback_type": "like",
            "source": "storygraph",
        },
    ]
    captured = {}

    class FakeProfile:
        def __init__(self, recommender, mapping, feedback_events=None):
            captured["feedback_events"] = feedback_events

        def recommend(self, top_n):
            return pd.DataFrame()

    monkeypatch.setattr(
        app.state.storygraph_store,
        "get_user_mapping",
        lambda user_id: pd.DataFrame([{"storygraph_title": "Test"}]),
    )
    monkeypatch.setattr(
        isolated_feedback_store,
        "get_user_storygraph_feedback_events",
        lambda user_id: expected_feedback if user_id == "test-user" else [],
    )
    monkeypatch.setattr(
        "bookloop.api.main.StoryGraphProfile",
        FakeProfile,
    )

    response = client.post(
        "/recommendations/storygraph",
        json={"user_id": "test-user", "top_n": 10},
    )

    assert response.status_code == 200
    assert captured["feedback_events"] == expected_feedback


def test_submit_feedback_for_private_storygraph_book(
    client,
    isolated_feedback_store,
    monkeypatch,
):
    class FakeProfile:
        def __init__(self, recommender, mapping, feedback_events=None):
            self.feedback_events = feedback_events

        def recommend(self, top_n):
            return pd.DataFrame(
                [
                    {
                        "book_id": None,
                        "private_book_id": "storygraph:42",
                        "source": "storygraph",
                        "title": "Private Book",
                        "authors": "Private Author",
                        "score": 0.9,
                    }
                ]
            )

    monkeypatch.setattr(
        app.state.storygraph_store,
        "get_user_mapping",
        lambda user_id: pd.DataFrame([{"storygraph_title": "Test"}]),
    )
    monkeypatch.setattr(
        "bookloop.api.main.StoryGraphProfile",
        FakeProfile,
    )

    recommendations_response = client.post(
        "/recommendations/storygraph",
        json={"user_id": "test-user", "top_n": 10},
    )

    assert recommendations_response.status_code == 200

    recommendation_id = recommendations_response.json()["recommendation_id"]

    response = client.post(
        "/feedback",
        json={
            "recommendation_id": recommendation_id,
            "book_id": "storygraph:42",
            "feedback_type": "like",
            "rating": 5,
        },
    )

    assert response.status_code == 201

    feedback = response.json()["feedback"]

    assert feedback["recommendation_id"] == recommendation_id
    assert feedback["book_id"] == "storygraph:42"
    assert feedback["feedback_type"] == "like"
    assert feedback["rating"] == 5


def test_storygraph_feedback_is_user_isolated(
    client,
    isolated_feedback_store,
    monkeypatch,
):
    store = isolated_feedback_store

    user_1_batch = store.create_recommendation_batch(
        book_ids=["storygraph:42"],
        source="storygraph",
        model_version="storygraph-profile-v1",
        user_id="user-1",
    )

    store.add_feedback(
        recommendation_id=user_1_batch["recommendation_id"],
        book_id="storygraph:42",
        feedback_type="like",
        source="storygraph",
        model_version="storygraph-profile-v1",
    )

    assert store.get_user_feedback_events("user-1") == []
    assert store.get_user_feedback_events("user-2") == []
