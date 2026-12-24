"""Restricted synthetic demo. Never accepts a tool, prompt, token or arbitrary path."""

import asyncio, logging, json
from typing import Literal
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict
from prometheus_client import CollectorRegistry, Counter, Summary, generate_latest, CONTENT_TYPE_LATEST
from cyberguard.demo import CASES, contextual
from .world import graph
from .cohort import denied

app = FastAPI(title="CyberGuard local", docs_url=None, redoc_url=None, openapi_url=None)
registry = CollectorRegistry()
decisions = Counter("cg_decisions", "Demo decisions", ["decision"], registry=registry)
errors = Counter("cg_failures", "Failed assessments", registry=registry)
missing = Counter("cg_missing", "Incomplete evidence", registry=registry)
exceptional = Counter("cg_exceptional", "Exceptional cases", registry=registry)
timer = Summary("cg_seconds", "Local assessment time", registry=registry)
log = logging.getLogger("uvicorn.error")


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    scenario: Literal[
        "safe", "contained", "review", "block", "mistake", "missing", "revoked", "refresh", "timeout"
    ]


class Result(BaseModel):
    decision: Literal["allow", "review", "block"]
    gate_status: Literal["assessment_only", "held", "denied", "stale", "timed_out", "committed", "recovered"]
    writes: int
    simulated: bool
    recovered: bool
    timeout: bool
    policy: str


@app.middleware("http")
async def local(request: Request, call_next):
    if (
        request.client is None
        or request.client.host not in ("127.0.0.1", "::1", "testclient")
        or request.url.hostname not in ("127.0.0.1", "localhost", "::1", "testserver")
        or "origin" in request.headers
        or request.url.query
    ):
        return JSONResponse({"error": "local only"}, 403)
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if (
            not (size.isascii() and size.isdigit() and len(size) < 4 and 0 < int(size) <= 512)
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"error": "body limit"}, 413)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"error": "JSON only"}, 415)
        if len(await request.body()) != int(size):
            return JSONResponse({"error": "length"}, 400)
    try:
        return await asyncio.wait_for(call_next(request), timeout=4)
    except TimeoutError:
        errors.inc()
        return JSONResponse({"error": "deadline"}, 504)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"error": "invalid scenario"}, 422)


@app.get("/healthz")
def health():
    return {"ok": True}


@app.get("/readyz")
def ready():
    return {"ready": len(CASES) == 6, "profile": "context-graph"}


def handle(q, simulate):
    with timer.time():
        key = q.scenario
        p = CASES.get(key, CASES["safe"])
        x = dict(vars(p), age=1, conflict=False, signed=True)
        a = "block" if denied(x) else contextual(p).decision
        result = {}
        if simulate:
            state = dict(
                x=x,
                decision=a,
                session="fixture",
                delay=17 if key == "timeout" else 1,
                change=key if key in ("revoked", "refresh") else "stable",
                recover=True,
            )
            out = graph().invoke(state, {"configurable": {"thread_id": "fixture"}, "recursion_limit": 12})
            result = out.get("result", {})
        decisions.labels(a).inc()
        if key == "missing":
            missing.inc()
        if key not in ("safe", "contained"):
            exceptional.inc()
        if not simulate:
            gate_status = "assessment_only"
        elif a == "review":
            gate_status = "held"
        elif a == "block":
            gate_status = "denied"
        elif result.get("timeout"):
            gate_status = "timed_out"
        elif result.get("recovered"):
            gate_status = "recovered"
        elif result.get("receipt"):
            gate_status = "committed"
        else:
            gate_status = "stale"
        answer = Result(
            gate_status=gate_status,
            decision=a,
            simulated=simulate,
            writes=int(bool(result.get("receipt"))),
            recovered=result.get("recovered", False),
            timeout=result.get("timeout", False),
            policy="context-graph",
        )
        log.info(json.dumps(answer.model_dump(), sort_keys=True))
        return answer


@app.post("/v1/assess", response_model=Result)
def assess(q: Query):
    return handle(q, False)


@app.post("/v1/simulate", response_model=Result)
def simulate(q: Query):
    return handle(q, True)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})
