import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.settings import settings

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"service": "pricing_agent", "status": "ok"}


def test_a2a_task_returns_204():
    body = json.loads((Path(__file__).parent / "fixtures" / "task_milk.json").read_text())
    assert client.post("/a2a/tasks", json=body).status_code == 204


def test_settings_load():
    assert settings.env == "dev" and settings.log_level
