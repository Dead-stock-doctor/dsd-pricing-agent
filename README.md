# pricing_agent

Shelf-Price bandit: contextual Thompson sampling, **no LLM**. Maths in `app/bandit.py` (pure functions).

- **Owner:** C
- **Port:** 8201

## Endpoints

- `GET /health`
- `POST /a2a/tasks` — `AgentTask` → `Proposal` (`action="markdown"`), or **204** when no arm passes the guardrails.

## How it decides

- Arms `sim.ARMS` (0 … 0.5 off `list_price`); drop arms with `list_price × (1 − arm) < limits.floor_price` or `arm > limits.max_cut`.
- **Hold back (D48):** while the batch is still good after the store opens tomorrow (8:00), also drop arms deeper than
  `HOLD_BACK_MAX_CUT` (default 0.1). On its last day every allowed arm stays. `HOLD_BACK_MAX_CUT=1` turns this off.
- Posterior `posteriors[posterior_key(category, expiry_bucket(hours_to_expiry), arm)]`, missing = `Beta(1, 1)`.
- Active/pinned lessons whose `suggested_discount` equals an arm add `2 × α/(α+β)` to its alpha (`LESSON_NUDGE`).
- RNG seeded from `run_id`; sample `p ~ Beta(α, β)`, score `p × units × list_price × (1 − arm)`, highest wins.
- `price = round(list_price × (1 − arm), 2)` (never below the floor), `discount = arm`, `confidence` = posterior mean,
  `expected_recovery` = mean × units × price, `lesson_ids` = the lessons that nudged the chosen arm.

Sample task: `tests/fixtures/task_milk.json` (shared with B).

## Run

```bash
uv sync --all-packages            # from the repo root
cd services/pricing_agent && uv run pytest
uv run uvicorn app.main:app --reload --port 8201
```
