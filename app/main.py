"""pricing_agent (C, :8201): Shelf-Price bandit (A2A agent, no LLM). Stub: endpoints answer 501 until C builds them."""
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse

from dsd_contracts import AgentTask, Proposal

SERVICE, OWNER = "pricing_agent", "C"
app = FastAPI(title="pricing_agent", description="Shelf-Price bandit (A2A agent, no LLM)")


def todo() -> JSONResponse:
    return JSONResponse(status_code=501, content={"todo": OWNER})


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


@app.post("/a2a/tasks", response_model=Proposal, status_code=200, responses={204: {"description": "No proposal"}})
async def a2a_task(task: AgentTask):
    return Response(status_code=204)  # TODO (C): propose
