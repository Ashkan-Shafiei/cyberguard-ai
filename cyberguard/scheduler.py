"""Conservative single-job launcher. Explicit partition, resource caps and durable receipts."""
import os
import re
import shutil
import socket
import sys
import time
from pathlib import Path
from .common import ROOT, require, cfg, load, dump, write, now, gitrev, codehash, run_command
from .local import check_allocation, model_info
from .rtx import probe, pilot, weights_ready, knn
from .contracts import starter
from .study import run, check
from .workflow import pipeline

ODIN=Path("/nfs/home/ashkan/projects/cyberguard-ai")
STAGES={"cpu":("cpu",30,8),"probe":("rtx_probe",10,8),"pilot":("rtx_pilot",20,16),
        "eval":("rtx_eval",15,8),"models":("rtx_models",120,24)}
TRACK=ROOT/"runs"/"odin"
STATE=TRACK/"reports/run_state.json"


def template(stage):
    return ROOT/"scripts/slurm"/(STAGES[stage][0]+".sbatch")


def validate(stage,content):
    require(stage in STAGES,"unknown stage")
    name,t,mem=STAGES[stage]
    expected=["--partition=RTX","--nodes=1","--ntasks=1","--cpus-per-task=2",f"--mem={mem}G"]
    if stage!="cpu":
        expected+=["--gres=gpu:2080_ti:1"]
    expected+=[f"--time={t//60:02}:{t%60:02}:00","--job-name=cg-"+stage,
               "--output=logs/cg-"+stage+"-%j.out"]
    lines=content.splitlines()
    require("\r" not in content and lines[0]=="#!/usr/bin/env bash" and
            lines[1:len(expected)+1]==["#SBATCH "+v for v in expected] and
            not any(x.lstrip().startswith("#SBATCH") for x in lines[len(expected)+1:]),"directive mismatch")
    require("set -euo pipefail" in lines and "umask 077" in lines and
            'cd /nfs/home/ashkan/projects/cyberguard-ai' in lines and
            not re.search(r'(?:export\s+)?CUDA_VISIBLE_DEVICES\s*=',content),"unsafe worker setup")


def command(stage,run_id,signature,dry=False):
    validate(stage,template(stage).read_bytes().decode("utf-8"))
    require(re.fullmatch(r"[a-z0-9-]{1,60}",run_id) and re.fullmatch("[0-9a-f]{64}",signature),"invalid job arguments")
    cmd=["sbatch","--parsable","--partition=RTX"]
    if stage!="cpu":
        cmd+=["--gres=gpu:2080_ti:1"]
    if dry:
        cmd+=["--test-only"]
    return cmd+[template(stage).relative_to(ROOT).as_posix(),run_id,signature]


def plan():
    return [dict(stage=s,minutes=t,gpu=s!="cpu",command=command(s,"preview",codehash()))
            for s,(_,t,_) in STAGES.items()]


def host(worker_mode=False):
    require(ROOT==ODIN and Path.cwd().resolve()==ROOT and sys.version_info[:2]==(3,12),
            "expected the existing CyberGuard checkout on Odin and Python 3.12")
    require(Path(sys.prefix).resolve()==(ROOT/".venv").resolve(), "use .venv/bin/python")
    require(ROOT.stat().st_mode&0o777==0o700 and ROOT.stat().st_uid==os.getuid(),"verify project mode 700 and ownership")
    for d in ("runs","logs","private"):
        require(not (ROOT/d).is_symlink(),"no linked output directories")
    require(gitrev() and run_command(["git","branch","--show-current"]).returncode==0,"git checkout required")
    for p in (".venv/bin/python","private/test","runs/test","logs/test"):
        require(run_command(["git","check-ignore","-q",p]).returncode==0,"missing project exclusion")
    if not worker_mode:
        require(socket.gethostname().split(".")[0]=="odin" and not os.getenv("SLURM_JOB_ID"),
                "run the submission helper on odin only")
        require(not any(k.startswith("SBATCH_") for k in os.environ),"remove inherited SBATCH overrides")
        require(all(shutil.which(x) for x in ("bash","sbatch","squeue","sinfo")),"missing scheduler tools")


def worker(stage,run_id,signature):
    require(stage in STAGES and re.fullmatch(r"[a-z0-9-]{1,60}",run_id),"worker id")
    host(True)
    check_allocation(os.environ,stage!="cpu")
    require(codehash()==signature,"study changed after submission")
    require(int(os.getenv("SLURM_NNODES","1"))==1 and int(os.getenv("SLURM_NTASKS","1"))==1,
            "unexpected node or task count")
    folder=TRACK/run_id
    folder.mkdir(exist_ok=False)
    if stage=="cpu":
        result=pipeline(folder)
    elif stage=="probe":
        result=probe()
    elif stage=="pilot":
        result=pilot(folder)
    elif stage=="eval":
        result=knn(*starter(),folder)
    else:
        state=load(STATE)
        passed=state["completed"]
        require(set(passed)>={"cpu","probe","pilot","eval"},"missing gates")
        info=load(TRACK/passed["pilot"]/"receipt.json")["result"]
        require(info["model_gate"]=="READY" and weights_ready(cfg()),"model pilot not accepted")
        for role in ("actor","judge"):
            require(info[role]["model"]==model_info(cfg(),role),"model changed since pilot")
        s=run(folder/"study",real=True)
        result={"digest":s["result_sha256"],"dashboard":"study/dashboard.html"}
    require(codehash()==signature,"study changed during job")
    dump(folder/"receipt.json",dict(stage=stage,id=os.environ["SLURM_JOB_ID"],run=run_id,
            signature=signature,finished=now(),result=result))


def state_initial():
    return dict(signature=codehash(),created=now(),completed={},jobs=[],gpu_minutes=0,
                active=None,failed=None,model_status="WAITING",next="cpu")


def save(s):
    s["updated"]=now()
    dump(STATE,s)
    write(TRACK/"PROJECT_STATUS.md","# Odin run\n\nCompleted gates — "+(", ".join(s["completed"]) or "none")+
          "\n\nNext operation — "+s["next"]+"\n\nRequested GPU minutes — "+str(s["gpu_minutes"])+
          " of 480\n\nSee reports/run_state.json for job IDs and receipts.\n")


def preflight():
    host()
    for path in (ROOT/"logs",ROOT/"runs",TRACK,TRACK/"reports"):
        require(not path.is_symlink(),"no symlink directories")
        path.mkdir(mode=0o700,parents=True,exist_ok=True)
        path.chmod(0o700)
    info=run_command(["sinfo","--noheader","--partition=RTX","--format=%P|%a|%G|%l"])
    require(info.returncode==0 and any(row.startswith(("RTX|up|","RTX*|up|")) and "gpu:2080_ti:" in row
            for row in info.stdout.splitlines()),"RTX and typed GRES are unavailable")
    for k in STAGES:
        validate(k,template(k).read_bytes().decode())
        require(run_command(["bash","-n",str(template(k))]).returncode==0,"invalid bash")
    limits="unknown"
    if shutil.which("sacctmgr"):
        a=run_command(["sacctmgr","-nP","show","assoc","where","user="+os.environ["USER"],
                       "format=Partition,MaxWall,MaxJobs,MaxTRES"])
        if a.returncode==0 and a.stdout.strip():
            limits=a.stdout[:1200]
    dry="--test-only" in run_command(["sbatch","--help"]).stdout
    dump(TRACK/"reports/preflight.json",dict(checked=now(),partition=info.stdout.strip(),limits=limits,dry_supported=dry,
            revision=gitrev(),branch=run_command(["git","branch","--show-current"]).stdout.strip()))
    return dry


def reserve(s,stage):
    require(s["active"] is None and not s["failed"] and stage not in s["completed"],"duplicate or failed job")
    mins=0 if stage=="cpu" else STAGES[stage][1]
    require(s["gpu_minutes"]+mins<=480,"eight requested GPU-hours exhausted")
    ident=stage+"-"+str(time.time_ns())
    j=dict(stage=stage,run=ident,minutes=mins,id=None,status="SUBMITTING",created=now())
    s["gpu_minutes"]+=mins
    s["jobs"].append(j)
    s["active"]=len(s["jobs"])-1
    s["next"]="reconcile "+stage
    return j


def submit(s,stage,dry):
    pending=run_command(["squeue","--me","--noheader","--format=%j"])
    require(pending.returncode==0 and not any(l.strip().startswith("cg-") for l in pending.stdout.splitlines()),
            "cannot rule out another cg- job. Inspect squeue --me")
    if dry:
        dry_cmd=command(stage,"estimate",s["signature"],True)
        result=run_command([v for v in dry_cmd if v!="--parsable"])
        require(result.returncode==0,"SLURM --test-only failed for "+stage+" — "+result.stderr.strip()[:360])
    j=reserve(s,stage)
    save(s)
    r=run_command(command(stage,j["run"],s["signature"]))
    if r.returncode:
        j["status"]="REJECTED_OR_UNKNOWN"
        save(s)
        raise RuntimeError("Submission was not confirmed. Inspect squeue before reconciliation. "+r.stderr[:300])
    jid=r.stdout.strip().split(";")[0]
    require(jid.isdigit(),"unknown submission status. Inspect squeue --me")
    j.update(id=jid,status="SUBMITTED")
    save(s)
    print("Submitted",stage,jid,flush=True)


def validate_receipt(job,signature):
    folder=TRACK/job["run"]
    r=load(folder/"receipt.json")
    require(all(r[k]==job[k] for k in ("stage","run","id")) and r["signature"]==signature,"receipt mismatch")
    stage=job["stage"]
    if stage in ("cpu","models"):
        s=check(folder/"study")
        require(s["result_sha256"]==r["result"]["digest"],"invalid study digest")
        if stage=="cpu":
            require(check(folder/"replica")["result_sha256"]==s["result_sha256"],"replica mismatch")
    else:
        gpu=r["result"] if stage=="probe" else r["result"]["cuda" if stage=="pilot" else "test"]
        require(gpu["cpu_parity"] and gpu["capability"]==[7,5],"GPU verification failed")
        if stage=="eval":
            require(r["result"]["with_mandatory"]["n"]==192,"partial GPU output")
    return r


def reconcile(s):
    j=s["jobs"][s["active"]]
    require(j["id"],"uncertain submission. Inspect squeue --me and accounting. See docs/odin.md")
    jid=j["id"]
    q=run_command(["squeue","--noheader","--me","--format=%A|%T"])
    require(q.returncode==0,"queue unavailable. Rerun odin to reconcile")
    active=[l.split("|")[1].strip() for l in q.stdout.splitlines() if l.strip().startswith(jid+"|")]
    if active:
        if j["status"]!=active[0]:
            j["status"]=active[0]
            print(jid,j["status"],flush=True)
            save(s)
        return False
    state=exitcode=None
    if shutil.which("sacct"):
        a=run_command(["sacct","-n","-P","-j",jid,"--format=JobIDRaw,State,ExitCode"])
        for row in a.stdout.splitlines():
            fields=row.strip().split("|")
            if len(fields)>=3 and fields[0]==jid:
                state,exitcode=fields[1].split()[0].rstrip("+"),fields[2]
    if not state and shutil.which("scontrol"):
        a=run_command(["scontrol","show","job","-o",jid])
        st=re.search(r"JobState=(\w+)",a.stdout)
        ex=re.search(r"ExitCode=(\d+:\d+)",a.stdout)
        if st and ex:
            state,exitcode=st[1],ex[1]
    if not state or state in ("PENDING","RUNNING","COMPLETING","SUSPENDED","CONFIGURING","REQUEUED"):
        j["checks"]=j.get("checks",0)+1
        save(s)
        require(j["checks"]<=6,"accounting unconfirmed. Verify on Odin. Job remains tracked")
        return False
    j.update(status=state,exit_code=exitcode)
    if state=="COMPLETED" and exitcode=="0:0":
        try:
            r=validate_receipt(j,s["signature"])
        except (OSError,ValueError,KeyError):
            j["status"]="OUTPUT_INVALID"
        else:
            s["completed"][j["stage"]]=j["run"]
            if j["stage"]=="pilot":
                s["model_status"]=r["result"]["model_gate"]
                s["model_reason"]=r["result"]["model_reason"]
            if j["stage"]=="models":
                s["model_status"]="COMPLETED"
            s["active"]=None
            s["next"]="advance"
            save(s)
            print("Verified",j["stage"],jid,flush=True)
            return True
    s.update(active=None,failed=j["stage"],next="inspect logs and retry explicitly")
    save(s)
    raise RuntimeError("job "+jid+" failed or output missing. Inspect logs/")


def odin(retry=False,once=False):
    dry=preflight()
    import fcntl
    with (TRACK/"submit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s=load(STATE) if STATE.exists() else state_initial()
        require(s["signature"]==codehash(),"code changed. Keep prior receipts and follow docs/odin.md")
        if retry and s["failed"]:
            s["failed"]=None
            save(s)
        require(not s["failed"],"inspect failed job before using odin --retry")
        while True:
            if s["active"] is not None:
                if not reconcile(s):
                    if once:
                        return s
                    time.sleep(20)
                    continue
            remaining=[k for k in STAGES if k not in s["completed"]]
            if remaining==["models"] and s["model_status"]!="READY":
                if retry and weights_ready(cfg()):
                    s["completed"].pop("pilot")
                    remaining=["pilot","models"]
                    retry=False
                else:
                    s["next"]="approved actor and judge or a valid pilot required. See docs/models.md"
                    save(s)
                    return s
            if not remaining:
                s["next"]="done. Review reports"
                save(s)
                return s
            submit(s,remaining[0],dry)
            if once:
                return s
