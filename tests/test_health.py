import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.settings import settings
from dsd_contracts import AgentTask, Proposal

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "task_milk.json").read_text())
client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"service": "pricing_agent", "status": "ok"}


def test_settings_load():
    assert settings.env == "dev" and settings.log_level


def test_fixture_matches_brief():
    t = AgentTask.model_validate(FIXTURE)
    b, lim = t.batch, t.limits
    assert (b.category, b.units, b.unit_cost, b.list_price, b.price, b.floor_price, b.hours_to_expiry) == \
        ("dairy", 40, 38, 60, 60, 30, 10)
    assert (lim.floor_price, lim.max_cut, lim.auto_max_cut, lim.step) == (38, 0.5, 0.3, 0.05)
    assert len(t.stock) == 7 and t.lessons == [] and t.posteriors == {}
    assert b.sku not in {s.sku for s in t.stock}  # D38: the batch is only in task.batch


def test_a2a_returns_valid_proposal():
    r = client.post("/a2a/tasks", json=FIXTURE)
    p = Proposal.model_validate(r.json())
    assert r.status_code == 200 and p.agent == "shelf_price" and p.action == "markdown"
    assert p.price >= FIXTURE["limits"]["floor_price"] and p.discount <= 0.5
    assert abs(p.discount - (1 - p.price / 60)) < 1e-9


def test_metrics_endpoint():
    """D61: every service serves Prometheus metrics at /metrics."""
    from fastapi.testclient import TestClient as _Client

    r = _Client(app).get("/metrics")
    assert r.status_code == 200 and "dsd_llm_calls_total" in r.text
