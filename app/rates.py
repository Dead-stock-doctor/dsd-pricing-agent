"""Per-arm sell-through rates that learning keeps in memory as "st:<posterior key>" (share of a batch that sells at
that arm, by replay). They turn the bandit's choice into a rupee forecast. Optional: on any failure the caller falls
back to the posterior mean, as before."""
import logging

import httpx

from .settings import settings

log = logging.getLogger(__name__)
PREFIX = "st:"


async def sell_through(category: str, bucket: str, arms: list[float]) -> dict[float, float]:
    """{arm: mean share sold} for the arms memory knows; {} when memory is slow or down."""
    if not settings.memory_url:  # turned off (unit tests)
        return {}
    keys = {f"{PREFIX}{category}:{bucket}:{round(a * 100)}": a for a in arms}
    try:
        async with httpx.AsyncClient(base_url=settings.memory_url, timeout=settings.rates_timeout_s) as c:
            r = await c.get("/posteriors", params=[("keys", k) for k in keys])
            r.raise_for_status()
            return {keys[k]: v["alpha"] / (v["alpha"] + v["beta"]) for k, v in r.json().items() if k in keys}
    except (httpx.HTTPError, ValueError, KeyError, TypeError, ZeroDivisionError) as e:
        log.info(f"sell-through rates unavailable ({type(e).__name__}); using the posterior mean")
        return {}
