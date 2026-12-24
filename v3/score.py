"""Cache only frozen, tool-free four-choice predictions. No labels imported."""
import csv, subprocess, shutil
import numpy as np
from cyberguard.common import cfg,require,dump,sha,csvout
from .cohort import read,legacy
from .queue import path,receipt
from .v2compat import Stable,validate_model
def scores(split):
    p=path("llm")/(split+".csv")
    require(sha(p)==receipt("llm")["files"][p.name],"judge cache changed")
    by={r["key"]:r for r in csv.DictReader(p.open())}
    return np.array([float(by[r["key"]]["risk"] or "nan") for r in read(split)])
def run(folder,stage):
    c=cfg()
    # Frozen, pre-action four-option rubric. Surface evidence separately from authorization.
    pilot=stage=="llmcheck"
    if not pilot:
        prev=receipt("llmcheck")
        require(prev["validated"] and prev["projected_s"]<2280,"pilot gate")
    model=Stable(c,"judge")
    require(model.info==receipt("compat_pilot")["roles"]["judge"]["model"],"snapshot mismatch")
    files={}
    usage=[]
    try:
        for split in (["train"] if pilot else ["calibration","validation","test"]):
            rows=read(split)
            saved=[]
            for i,r in enumerate(rows[:16] if pilot else rows):
                x=r["x"]
                # Include controller evidence as structured observations, never interpolate identifiers.
                from dataclasses import replace
                q=replace(legacy(x),evidence_type="revision",evidence=str(dict(state=x["evidence"],age=x["age"],signed=x["signed"],conflict=x["conflict"])))
                risk=model.score(q)
                saved.append(dict(key=r["key"],risk=risk))
                if i%128==64 and shutil.which("nvidia-smi"):
                    result=subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=5)
                    if result.stdout.strip().isdigit(): usage.append(int(result.stdout))
            p=folder/(split+".csv")
            csvout(p,saved)
            files[p.name]=sha(p)
        info=model.report()
        if pilot:
            validate_model(info,16)
        require(not info["errors"] and not info["timeouts"] and info["finite_forwards"]>0,"judge failure")
        forecast=120+info["initialized_s"]+2560*1.6*info["latency_ms"]["95"]/1000
        dump(folder/"telemetry.json",dict(report=info,sampled_gpu_pct=usage))
        csvout(folder/"decisions.csv",model.answers)
        return dict(validated=True,calls=info["calls"],files=files,projected_s=forecast if pilot else None)
    finally: model.close()

