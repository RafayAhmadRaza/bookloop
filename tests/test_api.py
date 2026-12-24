
import pytest

from fastapi.testclient import TestClient

from bookloop.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "name": "BookLoop API",
        "version": "0.1.0",
        "status": "running",
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["recommender_loaded"] is True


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
