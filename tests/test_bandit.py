import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import bandit as B
from app.main import app
from dsd_contracts import ARMS, AgentTask, Beta, Guardrails, Lesson, posterior_key

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "task_milk.json").read_text())
client = TestClient(app)


def task(**over) -> AgentTask:
    return AgentTask.model_validate(FIXTURE).model_copy(update=over)


FIXTURE_BATCH = AgentTask.model_validate(FIXTURE).batch


def lesson(arm, status="active", a=4.0, b=1.0, lid="L1"):
    return Lesson(lesson_id=lid, situation="s", advice="a", suggested_discount=arm, alpha=a, beta=b, status=status)


def test_eligible_arms():
    assert B.eligible_arms(60, Guardrails(floor_price=30)) == list(ARMS)
    assert B.eligible_arms(60, Guardrails(floor_price=38)) == [0.0, 0.1, 0.2, 0.3]  # 0.4 -> 36 < 38
    assert B.eligible_arms(60, Guardrails(floor_price=0, max_cut=0.25)) == [0.0, 0.1, 0.2]
    assert B.eligible_arms(60, Guardrails(floor_price=61)) == []


def test_posterior_default_and_nudge():
    params, nudged = B.arm_params([0.0, 0.3], "dairy", "6-12", {"dairy:6-12:0": Beta(alpha=3, beta=2)},
                                  [lesson(0.3), lesson(0.30000000001, status="pinned", lid="L2"),
                                   lesson(0.3, status="candidate", lid="L3"), lesson(0.3, status="retired", lid="L4"),
                                   lesson(0.2, lid="L5"), lesson(None, lid="L6")])
    assert params[0.0] == (3, 2)
    assert params[0.3] == pytest.approx((1 + 2 * 0.8 * 2, 1))
    assert nudged == {0.0: [], 0.3: ["L1", "L2"]}


def test_same_task_twice_identical():
    assert B.propose(task()) == B.propose(task())
    assert client.post("/a2a/tasks", json=FIXTURE).json() == client.post("/a2a/tasks", json=FIXTURE).json()


def test_seed_ignores_run_id_but_not_the_decision():
    """Two runs of the same simulated day get the same draws; another batch or hour gets new ones."""
    assert B.seed_for(task(run_id="d1h21-B-MILK-001-aaaa")) == B.seed_for(task(run_id="d1h21-B-MILK-001-bbbb"))
    other_hour = task(context=task().context.model_copy(update={"hour": 15}))
    other_batch = task(batch=FIXTURE_BATCH.model_copy(update={"batch_id": "B-MILK-002"}))
    assert len({B.seed_for(task()), B.seed_for(other_hour), B.seed_for(other_batch)}) == 3


def test_fixture_proposal():
    p = B.propose(task())
    assert p.action == "markdown" and p.discount in (0.0, 0.1, 0.2, 0.3)
    assert p.price == round(60 * (1 - p.discount), 2) >= 38
    assert abs(p.discount - (1 - p.price / 60)) < 1e-9 and 0 <= p.confidence <= 1
    assert f"{round(p.discount * 100)}%" in p.rationale and "6-12h" in p.rationale


def test_no_arm_is_204():
    body = json.loads(json.dumps(FIXTURE))
    body["limits"]["floor_price"] = 70
    assert client.post("/a2a/tasks", json=body).status_code == 204


def test_property_200_random_tasks():
    rng = np.random.default_rng(7)
    for i in range(200):
        t = task(run_id=f"prop-{i}")
        t.batch.list_price = round(float(rng.uniform(10, 500)), 2)
        t.batch.units = int(rng.integers(1, 200))
        t.batch.hours_to_expiry = float(rng.uniform(0, 72))
        t.limits = Guardrails(floor_price=round(float(rng.uniform(0, 1.1)) * t.batch.list_price, 2),
                              max_cut=float(rng.choice([0.0, 0.15, 0.25, 0.5])))
        bucket = B.expiry_bucket(t.batch.hours_to_expiry)
        t.posteriors = {posterior_key("dairy", bucket, a): Beta(alpha=float(rng.uniform(0.5, 20)),
                                                                beta=float(rng.uniform(0.5, 20))) for a in ARMS}
        t.lessons = [lesson(float(rng.choice(ARMS)), a=float(rng.uniform(1, 10)))]
        p = B.propose(t)
        if p is None:
            assert B.eligible_arms(t.batch.list_price, t.limits) == []
            continue
        assert p.price >= t.limits.floor_price
        assert p.discount <= t.limits.max_cut + 1e-9


def test_lesson_raises_03_arm_frequency():
    def freq(lessons, n=1000):
        c = Counter(B.propose(task(batch=FIXTURE_BATCH.model_copy(update={"batch_id": f"stat-{i}"}),
                                   lessons=lessons)).discount for i in range(n))
        return c[0.3] / n

    base, nudged = freq([]), freq([lesson(0.3, a=8, b=2)])
    assert nudged > base + 0.05, (base, nudged)


def test_response_time_under_200ms():
    client.post("/a2a/tasks", json=FIXTURE)
    t0 = time.perf_counter()
    for _ in range(20):
        client.post("/a2a/tasks", json=FIXTURE)
    assert (time.perf_counter() - t0) / 20 < 0.2


def test_best_arm_posteriors_are_not_weighed_by_price_again():
    """0% was best 45% of the time and 30% was best 55%: "best" picks 30%; p x price would pick 0%."""
    from app.bandit import choose
    params = {0.0: (450.0, 550.0), 0.3: (550.0, 450.0)}          # tight posteriors, so draws stay near the means
    assert choose(params, 40, 60.0, seed=1, score_by="best").arm == 0.3
    assert choose(params, 40, 60.0, seed=1, score_by="revenue").arm == 0.0


def test_default_scoring_is_best():
    from app.settings import settings
    assert settings.bandit_score == "best"


def test_expected_recovery_uses_the_learnt_sell_through_rate():
    from app.bandit import propose
    task = AgentTask.model_validate(FIXTURE)
    base = propose(task)
    rated = propose(task, {a: 0.8 for a in ARMS})                 # same seed, same arm; only the forecast changes
    assert rated.discount == base.discount and rated.price == base.price
    assert rated.expected_recovery == round(0.8 * task.batch.units * rated.price, 2)
    assert "expected to sell 80%" in rated.rationale


async def test_rates_fall_back_quietly_when_memory_is_down(monkeypatch):
    import httpx
    import respx

    from app import rates
    from app.settings import settings
    monkeypatch.setattr(settings, "memory_url", "http://memory")
    with respx.mock:
        respx.get("http://memory/posteriors").mock(side_effect=httpx.ConnectError("down"))
        assert await rates.sell_through("dairy", "6-12", [0.0, 0.1]) == {}
        respx.get("http://memory/posteriors").mock(return_value=httpx.Response(200, json={
            "st:dairy:6-12:10": {"alpha": 3.0, "beta": 1.0}}))
        assert await rates.sell_through("dairy", "6-12", [0.0, 0.1]) == {0.1: 0.75}


def test_sells_tomorrow_depends_on_the_next_opening():
    assert not B.sells_tomorrow(10, hour=11)       # expires tonight
    assert not B.sells_tomorrow(21, hour=11)       # expires at 8:00 tomorrow, just as the store opens
    assert B.sells_tomorrow(22, hour=11)
    assert B.sells_tomorrow(12, hour=21)


def test_hold_back_only_limits_batches_that_sell_again_tomorrow():
    arms = [0.0, 0.1, 0.2, 0.3]
    assert B.hold_back(arms, 30, 11, max_cut=0.1) == [0.0, 0.1]
    assert B.hold_back(arms, 30, 11, max_cut=0.0) == [0.0]
    assert B.hold_back(arms, 10, 11, max_cut=0.1) == arms   # last day: every arm stays
    assert B.hold_back(arms, 30, 11, max_cut=1.0) == arms   # off


def test_hold_back_is_on_by_default_and_works_through_propose(monkeypatch):
    from app.settings import Settings, settings
    assert Settings(_env_file=None).hold_back_max_cut == 0.1
    tasks = [task(batch=FIXTURE_BATCH.model_copy(update={"batch_id": f"hold-{i}", "hours_to_expiry": 40.0}))
             for i in range(50)]
    monkeypatch.setattr(settings, "hold_back_max_cut", 1.0)
    assert max(B.propose(t).discount for t in tasks) > 0.1
    monkeypatch.setattr(settings, "hold_back_max_cut", 0.1)
    assert max(B.propose(t).discount for t in tasks) == 0.1
