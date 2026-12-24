"""Reproducibility checks, status records and optional benchmark imports."""
from collections import Counter
import importlib.metadata
import importlib.util
from pathlib import Path
import re
import sys
from .common import ROOT, cfg, now, machine, load, require, run_command, write, dump
from .contracts import starter
from .study import run, check
from .external import collect


def verify(folder):
    require(sys.version_info[:2]==(3,12),"use CPython 3.12 for the frozen fixture")
    audit=folder/"reports/phase_0"
    audit.mkdir(exist_ok=True,parents=True)
    env=machine()
    if env["revision"]:
        g=run_command(["git","status","--porcelain","--untracked-files=normal"])
        env["initial_worktree"]="unknown" if g.returncode else ("changed" if g.stdout else "clean")
    packages={}
    for name in ("torch","transformers","safetensors","fastapi","httpx","langgraph","pydantic","uvicorn"):
        try:
            packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name]=None
    record=dict(start=now(),env=env,versions=packages,settings=cfg(),checks=[],inputs=load(ROOT/"checksums.json"))
    for args in (["scripts/check_pack.py"],["-m","unittest","discover","-s","tests","-v"],["scripts/reproduce_inputs.py"]):
        result=run_command([sys.executable,"-B",*args],timeout=300)
        log=(result.stdout+result.stderr).replace(str(ROOT),"<root>").replace(str(Path.home()),"<home>")
        write(audit/f"check_{len(record['checks'])+1}.txt",log)
        parsed=re.search(r"Ran (\d+) tests?",log)
        skips=re.search(r"skipped=(\d+)",log)
        rec=dict(command="python -B "+" ".join(args),exit_code=result.returncode,at=now())
        if parsed:
            rec.update(tests=int(parsed[1]),skipped=int(skips[1]) if skips else 0)
        record["checks"].append(rec)
        dump(audit/"reproducibility_manifest.json",record)
        print(rec,flush=True)
        require(result.returncode==0,"verification failed. Inspect "+str(audit))
    xs,ys,parts=starter()
    topo=Counter(y["topology"] for y in ys.values())
    family=Counter(y["family"] for y in ys.values())
    split={s:len(ids) for s,ids in parts.items()}
    require(topo=={"single":400,"multi":592} and len(family)==6 and
            split==dict(train=480,calibration=160,validation=160,test=192),"cohort mismatch")
    record.update(splits=split,topology=topo,families=family,task_groups=24,finished=now())
    dump(audit/"reproducibility_manifest.json",record)
    write(audit/"environment_audit.md",f"# Environment\n\nPython {env['python']} on {env['system']}, {env['arch']}. See the redacted manifest for package versions.\n")
    write(audit/"dataset_verification.md",f"# Input verification\n\nSix files matched. {len(xs)} prefixes, 496 pairs, 24 task groups, {topo['multi']} multi-agent and {topo['single']} single-agent episodes. The 25 reference entries stay separate.\n")
    write(audit/"phase_0_acceptance.md","# Starter checks passed\n\nSee individual exit codes and dependency-related skips. This gate establishes fixture integrity only.\n")
    return record


def pipeline(folder):
    folder.mkdir(exist_ok=True,parents=True)
    audit=verify(folder)
    first=run(folder/"study")
    again=run_command([sys.executable,"-B","run.py","replicate",str(folder.resolve())],timeout=420)
    require(again.returncode==0 and again.stdout.strip().endswith(first["result_sha256"]),"fresh process reproduction failed")
    second=check(folder/"replica")
    require(first["result_sha256"]==second["result_sha256"],"deterministic result mismatch")
    graph="BLOCKED"
    if importlib.util.find_spec("langgraph") is not None:
        graph_result=run(folder/"graph",graph=True)
        require(graph_result["result_sha256"]==first["result_sha256"],"graph engine parity failed")
        graph="PASS"
    external=collect(folder)
    status=dict(verified=audit["checks"],replica="PASS",digest=first["result_sha256"],langgraph=graph,
                external={k:r["status"] for k,r in external.items()},dashboard="study/dashboard.html")
    dump(folder/"pipeline.json",status)
    write(folder/"PROJECT_STATUS.md","# CyberGuard AI run\n\nInput checks and two independent Python processes passed. "
        +"The local dashboard is [here](study/dashboard.html).\n\n"+first["conclusion"]+
        "\n\nCheck pipeline.json for integrations and optional imports. See the scheduler receipt for GPU evidence.\n")
    return status
