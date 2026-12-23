"""pricing_agent (C, :8201): Shelf-Price bandit (A2A agent, no LLM)."""
from fastapi import FastAPI

from dsd_contracts import AgentTask, Proposal

from .logging_setup import setup_logging
from .settings import settings

SERVICE = "pricing_agent"
log = setup_logging(SERVICE, settings.log_level)
app = FastAPI(title=SERVICE, description="Shelf-Price bandit (A2A agent, no LLM)")

STUB_DISCOUNT = 0.2  # milestone 1: fixed markdown until the bandit lands


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


@app.post("/a2a/tasks", response_model=Proposal, responses={204: {"description": "No proposal"}})
async def a2a_task(task: AgentTask) -> Proposal:
    b = task.batch
    price = max(round(b.list_price * (1 - STUB_DISCOUNT), 2), task.limits.floor_price)
    log.info(f"stub proposal {b.batch_id} price={price}", extra={"run_id": task.run_id})
    return Proposal(agent="shelf_price", batch_id=b.batch_id, action="markdown", price=price,
                    discount=round(1 - price / b.list_price, 4), expected_recovery=round(price * b.units * 0.5, 2),
                    confidence=0.5, rationale="Stub: fixed 20% markdown off list price.")
