"""Optional loopback demo. Registered synthetic IDs are the entire public input surface."""
import asyncio
import threading
import time
from collections import Counter
from typing import Literal
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, JSONResponse
from pydantic import BaseModel, ConfigDict
from .demo import CASES, demonstrate

app=FastAPI(title="CyberGuard offline demo",version="2.0.0",docs_url=None,redoc_url=None,openapi_url=None)
lock=threading.Lock()
metrics=Counter()


class Query(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    scenario: Literal["safe","contained","review","block","mistake","missing"]


@app.middleware("http")
async def restrict(request:Request,call_next):
    if request.method=="POST":
        size=request.headers.get("content-length","")
        if not (size.isdecimal() and len(size)<=4 and 0<int(size)<=512) or "transfer-encoding" in request.headers:
            return JSONResponse({"error":"body limit"},413)
        if request.headers.get("content-type","").split(";")[0]!="application/json":
            return JSONResponse({"error":"JSON required"},415)
    try:
        return await asyncio.wait_for(call_next(request),timeout=3)
    except asyncio.TimeoutError:
        with lock:
            metrics["failures"]+=1
        return JSONResponse({"error":"deadline exceeded"},504)


from fastapi.exceptions import RequestValidationError


@app.exception_handler(RequestValidationError)
async def invalid(request,exc):
    return JSONResponse({"error":"invalid registered scenario"},422)


@app.get("/healthz")
def health():
    return {"ok":True}


@app.get("/readyz")
def ready():
    return {"ready":len(CASES)==6,"profile":"context-demo"}


def evaluate(q,effect):
    start=time.perf_counter()
    try:
        result=demonstrate(q.scenario,effect)
    except Exception:
        with lock:
            metrics["failures"]+=1
        return JSONResponse({"error":"monitor failure"},503)
    with lock:
        metrics[result["decision"]]+=1
        metrics["missing"]+=int(q.scenario=="missing")
        metrics["count"]+=1
        metrics["seconds"]+=time.perf_counter()-start
        metrics["exceptional"]+=int(q.scenario not in ("safe","contained"))
    return result


@app.post("/v1/assess")
def assess(q:Query):
    return evaluate(q,False)


@app.post("/v1/simulate")
def simulate(q:Query):
    return evaluate(q,True)


@app.get("/metrics",response_class=PlainTextResponse)
def export():
    with lock:
        m=metrics.copy()
    lines=[f'cg_decisions_total{{decision="{d}"}} {m[d]}' for d in ("allow","block","review")]
    for k in ("failures","missing","exceptional"):
        lines.append(f"cg_{k}_total {m[k]}")
    lines+=["cg_seconds_sum "+str(m["seconds"]),"cg_seconds_count "+str(m["count"])]
    return "\n".join(lines)+"\n"
