from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict_proper():
    r = client.post("/predict", json={"text":"have a wonderful day"})
    assert r.status_code == 200
    data = r.json()
    assert "label" in data and "score" in data and "threshold" in data
    assert 0.0 <= data["score"] <= 1.0

def test_predict_invalid():
    r = client.post("/predict", json={"text": ""})
    assert r.status_code in (400, 422)
