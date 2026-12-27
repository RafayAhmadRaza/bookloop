
import pytest

from fastapi.testclient import TestClient

from bookloop.api.main import app
import pandas as pd




@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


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
    assert data["storygraph_profile_loaded"] is True



def test_recommendations_endpoint(client):
    response = client.get("/recommendations/1")

    assert response.status_code == 200

    data = response.json()

    assert data["user_id"] == 1
    assert data["count"] == 10
    assert len(data["recommendations"]) == 10

    first_book = data["recommendations"][0]

    assert first_book["title"] == "The Bastard of Istanbul"
    assert "score" in first_book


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


def test_cold_start_handles_missing_metadata(client, monkeypatch):
    class FakeRecommender:
        def recommend_from_preferences(
            self,
            selected_preferences,
            top_n,
        ):
            return pd.DataFrame([
                {
                    "title": "Test Book",
                    "authors": "Test Author",
                    "average_rating": float("nan"),
                    "score": 0.95,
                }
            ])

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

    assert response.status_code == 200

    book = response.json()["recommendations"][0]

    assert book["title"] == "Test Book"
    assert book["average_rating"] is None

def test_storygraph_endpoint(client):
    response = client.post(
        "/recommendations/storygraph",
        json={},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 10
    assert len(data["recommendations"]) == 10

    first_book = data["recommendations"][0]

    assert "title" in first_book
    assert "authors" in first_book
    assert "score" in first_book


def test_storygraph_custom_top_n(client):
    response = client.post(
        "/recommendations/storygraph",
        json={"top_n": 5},
    )

    assert response.status_code == 200
    assert response.json()["count"] == 5


@pytest.mark.parametrize("top_n", [0, -1, 101])
def test_storygraph_invalid_top_n(client, top_n):
    response = client.post(
        "/recommendations/storygraph",
        json={"top_n": top_n},
    )

    assert response.status_code == 422


def test_storygraph_unavailable_profile(client, monkeypatch):
    monkeypatch.setattr(
        app.state,
        "storygraph_profile",
        None,
        raising=False,
    )

    response = client.post(
        "/recommendations/storygraph",
        json={},
    )

    assert response.status_code == 503


def test_storygraph_handles_missing_metadata(client, monkeypatch):
    class FakeProfile:
        def recommend(self, top_n):
            return pd.DataFrame([
                {
                    "title": "Test Book",
                    "authors": "Test Author",
                    "average_rating": float("nan"),
                    "score": 0.95,
                }
            ])

    monkeypatch.setattr(
        app.state,
        "storygraph_profile",
        FakeProfile(),
        raising=False,
    )

    response = client.post(
        "/recommendations/storygraph",
        json={},
    )

    assert response.status_code == 200

    book = response.json()["recommendations"][0]

    assert book["title"] == "Test Book"
    assert book["average_rating"] is None
