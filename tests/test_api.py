import pytest
from fastapi.testclient import TestClient

from conftest import needs_artifacts

pytestmark = needs_artifacts


@pytest.fixture(scope="module")
def client():
    from app import app
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"]


def test_emotions_returns_all_labels(client):
    body = client.post("/v1/emotions", json={"text": "Thank you so much for your help!"}).json()
    assert len(body["emotions"]) == 28
    assert all(0 <= p <= 1 for p in body["emotions"].values())
    assert "gratitude" in body["detected_emotions"]


def test_recommend_returns_grounded_explanations(client):
    body = client.post("/v1/flowers/recommend", json={"text": "I am so sorry, please forgive me.", "top_k": 5}).json()
    assert len(body["flowers"]) == 5
    assert all(flower["meanings"] and flower["sources"] and flower["why_ranked"] for flower in body["flowers"])


def test_generate_bouquet_respects_size_and_budget(client):
    response = client.post("/v1/bouquets/generate", json={
        "text": "I want to show her how much I appreciate having her in my life.",
        "budget": 50, "currency": "CAD", "total_stems": 12})
    assert response.status_code == 200
    bouquet = response.json()["bouquet"]
    assert bouquet["total_stems"] == 12
    assert bouquet["estimated_price"] is None
    assert bouquet["demo_price_total"] <= 50
    assert 0 <= bouquet["emotional_alignment"] <= 1
    assert len({f["flower_id"] for f in bouquet["flowers"]}) >= 3
    assert all(f["why_chosen"] and f["reasoning"]["role"] for f in bouquet["flowers"])
    assert bouquet["reasoning"]["summary"] and bouquet["reasoning"]["bouquet_mix"]


def test_only_text_is_required(client):
    assert client.post("/v1/bouquets/generate", json={"text": "Happy birthday, friend!"}).status_code == 200


@pytest.mark.parametrize("payload", [
    {},
    {"text": ""},
    {"text": "   "},
    {"text": "x" * 5000},
    {"text": "hello", "budget": -5},
    {"text": "hello", "total_stems": 0},
    {"text": "hello", "occasion": "halloween"},
    {"text": "hello", "currency": "dollars"},
    {"text": "hello", "unknown_field": 1},
])
def test_invalid_input_returns_422(client, payload):
    assert client.post("/v1/bouquets/generate", json=payload).status_code == 422


def test_impossible_budget_returns_422_with_reason(client):
    response = client.post("/v1/bouquets/generate", json={"text": "Thank you!", "budget": 2, "total_stems": 12})
    assert response.status_code == 422
    assert response.json()["warnings"]


def test_flowers_endpoints(client):
    listing = client.get("/v1/flowers", params={"name": "Rose"}).json()
    assert listing["count"] > 0 and all(f["name"] == "Rose" for f in listing["flowers"])
    first_id = listing["flowers"][0]["flower_id"]
    assert client.get(f"/v1/flowers/{first_id}").json()["flower_id"] == first_id
    assert client.get("/v1/flowers/99999").status_code == 404


def test_model_info(client):
    body = client.get("/v1/model/info").json()
    assert body["labels"][0] == "admiration" and len(body["thresholds"]) == 28
