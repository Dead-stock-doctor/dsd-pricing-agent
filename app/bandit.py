"""Contextual Thompson-sampling bandit for shelf markdowns. Pure functions, no I/O, no LLM."""
import hashlib
from dataclasses import dataclass

import numpy as np

from dsd_common.clock import OPEN_HOUR
from dsd_contracts import ARMS, AgentTask, Beta, Guardrails, Lesson, Proposal, expiry_bucket, posterior_key

from .settings import settings

LESSON_NUDGE = 2.0  # alpha += LESSON_NUDGE * mean(lesson)  (starting value)
NUDGING_STATUSES = {"active", "pinned"}
ARM_TOL = 1e-9


def arm_price(list_price: float, arm: float) -> float:
    return round(list_price * (1 - arm), 2)


def eligible_arms(list_price: float, limits: Guardrails) -> list[float]:
    return [a for a in ARMS
            if a <= limits.max_cut + ARM_TOL and list_price * (1 - a) >= limits.floor_price - ARM_TOL]


def sells_tomorrow(hours_to_expiry: float, hour: int) -> bool:
    """True when the batch is still good after the store opens tomorrow, so units left tonight are not wasted yet."""
    return hours_to_expiry > 24 - hour + OPEN_HOUR


def hold_back(arms: list[float], hours_to_expiry: float, hour: int, max_cut: float) -> list[float]:
    """Before a batch's last selling day, drop the arms deeper than max_cut: a unit sold cheaply today may be one that
    would have sold for more tomorrow, and learning cannot see that because it judges the last day only (D32)."""
    if max_cut >= 1 or not sells_tomorrow(hours_to_expiry, hour):
        return arms
    return [a for a in arms if a <= max_cut + ARM_TOL]


def lesson_mean(lesson: Lesson) -> float:
    return lesson.alpha / (lesson.alpha + lesson.beta)


def arm_params(arms: list[float], category: str, bucket: str, posteriors: dict[str, Beta],
               lessons: list[Lesson]) -> tuple[dict[float, tuple[float, float]], dict[float, list[str]]]:
    """Per-arm (alpha, beta) after lesson nudges, and which lessons nudged each arm."""
    params = {}
    for a in arms:
        b = posteriors.get(posterior_key(category, bucket, a), Beta())
        params[a] = (b.alpha, b.beta)
    nudged_by: dict[float, list[str]] = {a: [] for a in arms}
    for lesson in lessons:
        if lesson.status not in NUDGING_STATUSES or lesson.suggested_discount is None:
            continue
        for a in arms:
            if abs(lesson.suggested_discount - a) <= ARM_TOL:
                al, be = params[a]
                params[a] = (al + LESSON_NUDGE * lesson_mean(lesson), be)
                nudged_by[a].append(lesson.lesson_id)
    return params, nudged_by


def seed_for(task: AgentTask) -> int:
    """From the decision itself (batch, simulated day and hour), not run_id: the orchestrator's run_id carries a
    random event id, so two runs of the same day would sample differently and could not be compared."""
    key = f"{task.batch.batch_id}:{task.context.sim_day}:{task.context.hour}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


@dataclass(frozen=True)
class Choice:
    arm: float
    sample: float
    mean: float


def choose(params: dict[float, tuple[float, float]], units: int, list_price: float, seed: int,
           score_by: str | None = None) -> Choice:
    """Thompson sampling: one draw per arm, the highest score wins. With "best" (default) the score is the draw itself:
    since D41 the posterior says how often the arm was the best by replay, so multiplying by price counted the price
    twice and favoured 0%. "revenue" keeps p x price for sell-through posteriors."""
    rng = np.random.default_rng(seed)
    best, best_score = None, -1.0
    revenue = (score_by or settings.bandit_score) == "revenue"
    for a in sorted(params):  # fixed order keeps sampling deterministic
        al, be = params[a]
        p = float(rng.beta(al, be))
        score = p * units * list_price * (1 - a) if revenue else p
        if score > best_score:
            best_score, best = score, Choice(a, p, al / (al + be))
    assert best is not None
    return best


def propose(task: AgentTask, sell_through: dict[float, float] | None = None) -> Proposal | None:
    """sell_through: {arm: share of the batch that sells there}, learnt by replay; it makes expected_recovery a rupee
    forecast. Without it the posterior mean stands in (since D41 that is how often the arm was best)."""
    b, limits = task.batch, task.limits
    arms = hold_back(eligible_arms(b.list_price, limits), b.hours_to_expiry, task.context.hour,
                     settings.hold_back_max_cut)
    if not arms:
        return None
    bucket = expiry_bucket(b.hours_to_expiry)
    params, nudged_by = arm_params(arms, b.category, bucket, task.posteriors, task.lessons)
    c = choose(params, b.units, b.list_price, seed_for(task))
    price = max(arm_price(b.list_price, c.arm), limits.floor_price)
    lesson_ids = nudged_by[c.arm]
    why = f", nudged by lesson {', '.join(lesson_ids)}" if lesson_ids else ""
    rate = (sell_through or {}).get(c.arm)
    sells = f", expected to sell {rate:.0%}" if rate is not None else ""
    rationale = (f"Mark down {round(c.arm * 100)}% to Rs {price:.2f}: {b.category} with {bucket}h to expiry, "
                 f"posterior mean {c.mean:.2f} (sampled {c.sample:.2f}){sells}{why}.")
    return Proposal(agent="shelf_price", batch_id=b.batch_id, action="markdown", price=price, discount=c.arm,
                    expected_recovery=round((c.mean if rate is None else rate) * b.units * price, 2),
                    confidence=round(c.mean, 4),
                    rationale=rationale, lesson_ids=lesson_ids)
