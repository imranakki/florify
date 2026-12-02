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


def test_hostile_message_gets_a_notice_not_a_bouquet(client):
    response = client.post("/v1/bouquets/generate", json={"text": "i hate you"})
    assert response.status_code == 200
    body = response.json()
    assert body["notice"]["code"] == "hostile_message"
    assert body["bouquet"]["flowers"] == [] and body["bouquet"]["emotional_alignment"] is None


def test_web_ui_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "What do you want your <em>flowers</em> to say?" in page.text
    for path in ["/static/style.css", "/static/app.js", "/static/fonts/fraunces-latin.woff2"]:
        assert client.get(path).status_code == 200


def test_bouquet_flowers_carry_a_photo_or_none(client):
    body = client.post("/v1/bouquets/generate", json={"text": "Thank you for everything you did for me."}).json()
    for flower in body["bouquet"]["flowers"]:
        if flower["image_url"]:
            assert client.get(flower["image_url"]).status_code == 200
            assert flower["image_credit"]["license"] and flower["image_credit"]["source"].startswith("https://commons.wikimedia.org/")
        assert "cutout_url" in flower


def test_harm_and_self_harm_get_their_own_notice(client):
    harmful = client.post("/v1/bouquets/generate", json={"text": "i wish you die"}).json()
    assert harmful["notice"]["code"] == "harmful_message" and harmful["bouquet"]["flowers"] == []
    distress = client.post("/v1/bouquets/generate", json={"text": "i want to die"}).json()
    assert distress["notice"]["code"] == "self_harm" and "988" in distress["notice"]["text"]


class FakeCollector:
    def __init__(self):
        self.rows = []

    def add(self, record):
        self.rows.append(record)


@pytest.fixture
def collector(client):
    from app import STATE
    STATE["collector"] = fake = FakeCollector()
    yield fake
    STATE["collector"] = None


def test_collection_keeps_message_and_answer(client, collector):
    client.post("/v1/bouquets/generate", json={"text": "Thank you for always being there.", "occasion": "thank_you"})
    row = collector.rows[-1]
    assert row["text"] == "Thank you for always being there." and row["options"]["occasion"] == "thank_you"
    assert row["flowers"] and row["notice"] is None
    assert not {"ip", "client", "user_agent"} & set(row)


def test_collection_respects_opt_out(client, collector):
    client.post("/v1/bouquets/generate", json={"text": "Thank you for always being there.", "keep_message": False})
    assert collector.rows == []


def test_collection_flags_sensitive_messages(client, collector):
    client.post("/v1/bouquets/generate", json={"text": "I want to die"})
    assert collector.rows[-1]["notice"] == "self_harm"
