"""pricing_agent (C, :8201): Shelf-Price bandit (A2A agent, no LLM)."""
from fastapi import FastAPI, Response

from dsd_contracts import AgentTask, Proposal

from .bandit import propose
from .logging_setup import setup_logging
from .settings import settings

SERVICE = "pricing_agent"
log = setup_logging(SERVICE, settings.log_level)
app = FastAPI(title=SERVICE, description="Shelf-Price bandit (A2A agent, no LLM)")


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


@app.post("/a2a/tasks", response_model=Proposal, responses={204: {"description": "No eligible arm"}})
async def a2a_task(task: AgentTask):
    p = propose(task)
    if p is None:
        log.info("no eligible arm", extra={"run_id": task.run_id})
        return Response(status_code=204)
    log.info(f"proposal {p.batch_id} discount={p.discount} price={p.price}", extra={"run_id": task.run_id})
    return p
