from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_chat_accepts_valid_request():
    response = client.post("/api/chat", json={"message": "What is an IRS payment plan?"})
    assert response.status_code == 200
    payload = response.json()
    assert "answer" in payload
    assert "sources" in payload
    assert isinstance(payload["sources"], list)
    assert isinstance(payload["answer"], str)
    assert len(payload["answer"]) > 0


def test_chat_rejects_empty_message():
    response = client.post("/api/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_rejects_whitespace_only_message():
    response = client.post("/api/chat", json={"message": "   "})
    assert response.status_code == 422
