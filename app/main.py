"""pricing_agent (C, :8201): Shelf-Price bandit (A2A agent, no LLM)."""
from fastapi import FastAPI, Response

from dsd_common.metrics import instrument
from dsd_contracts import ARMS, AgentTask, Proposal, expiry_bucket

from . import rates
from .bandit import propose
from .logging_setup import setup_logging
from .settings import settings

SERVICE = "pricing_agent"
log = setup_logging(SERVICE, settings.log_level)
app = FastAPI(title=SERVICE, description="Shelf-Price bandit (A2A agent, no LLM)")
instrument(app)


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


@app.post("/a2a/tasks", response_model=Proposal, responses={204: {"description": "No eligible arm"}})
async def a2a_task(task: AgentTask):
    rates_by_arm = await rates.sell_through(task.batch.category, expiry_bucket(task.batch.hours_to_expiry), list(ARMS))
    p = propose(task, rates_by_arm)
    if p is None:
        log.info("no eligible arm", extra={"run_id": task.run_id})
        return Response(status_code=204)
    log.info(f"proposal {p.batch_id} discount={p.discount} price={p.price}", extra={"run_id": task.run_id})
    return p
