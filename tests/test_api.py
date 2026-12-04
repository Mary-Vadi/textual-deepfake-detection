import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tests.conftest import ai_text  # noqa: E402
from textsleuth.api import create_app  # noqa: E402
from textsleuth.narrator import OpenAICompatibleNarrator  # noqa: E402


@pytest.fixture
def client(detector):
    with TestClient(create_app(detector=detector)) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["agents"] == ["stylometric", "statistical", "semantic"]


def test_analyse(client, rng):
    r = client.post("/analyse", json={"text": ai_text(rng)})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "ai"
    assert {f["agent"] for f in body["findings"]} == {"stylometric", "statistical", "semantic"}
    assert "elapsed_ms" in body


def test_empty_text_is_rejected(client):
    assert client.post("/analyse", json={"text": ""}).status_code == 422


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "TextSleuth" in r.text


def test_not_ready_without_models(tmp_path):
    with TestClient(create_app(models_dir=str(tmp_path))) as c:
        assert c.get("/health").json()["status"] == "not_ready"
        assert c.post("/analyse", json={"text": "hello"}).status_code == 503


def test_narrator_payload_has_no_raw_text(detector, rng):
    text = ai_text(rng)
    report = detector.analyse(text, scan_segments=False)
    payload = OpenAICompatibleNarrator("http://x", "m").payload(report)
    assert text not in payload["messages"][1]["content"]
