
import pytest

from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_root():

    response = client.get("/")

    assert response.status_code == 200


def test_health():

    response = client.get("/health")

    assert response.status_code == 200


def test_kpis():

    response = client.get("/api/kpis")

    assert response.status_code == 200

    assert response.json()["total_orders"] == 99441


def test_chat():

    response = client.post(
        "/api/chat",
        json={
            "question": "What is the total GMV?"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["route"] == "SQL"

    assert data["status"] == "success"


def test_invalid_horizon():

    response = client.post(
        "/api/chat",
        json={
            "question": "Forecast demand",
            "horizon_days": 100
        }
    )

    assert response.status_code == 422


def test_empty_question():

    response = client.post(
        "/api/chat",
        json={"question": ""}
    )

    assert response.status_code == 422
