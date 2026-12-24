"""CyberGuard command line. All scheduler entry points are explicit."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
from cyberguard.common import ROOT, dump, new_run, load, require, cfg, sha
from cyberguard.local import check_allocation, private_path
from cyberguard.scheduler import STATE, TRACK, plan, worker, odin
from cyberguard.workflow import pipeline, verify
from cyberguard.study import run
from cyberguard.external import collect


def show(s):
    if not s:
        print("No SLURM jobs recorded")
        return
    print("Requested GPU minutes",s["gpu_minutes"],"/ 480")
    for j in s["jobs"]:
        print(j["stage"],j["id"],j["status"])
    print("Optional LLM",s["model_status"],s.get("model_reason",""))
    print("Next",s["next"])
    for stage,sub in s["completed"].items():
        print(stage,TRACK/sub/("study/dashboard.html" if stage in ("cpu","models") else "receipt.json"))


def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser(description="CyberGuard AI | offline starter or guarded RTX SLURM pipeline")
    sub=ap.add_subparsers(dest="action",required=True)
    for k in ("verify","run","smoke","plan","status","external"):
        sub.add_parser(k)
    sl=sub.add_parser("odin")
    sl.add_argument("--retry",action="store_true")
    sl.add_argument("--once",action="store_true",help="Submit or check once and return")
    w=sub.add_parser("worker")
    w.add_argument("stage")
    w.add_argument("run_id")
    w.add_argument("signature")
    sub.add_parser("replicate").add_argument("root")
    model=sub.add_parser("model-index")
    model.add_argument("role",choices=("actor","judge"))
    args=ap.parse_args()
    action=args.action
    if action=="plan":
        print(json.dumps(plan(),indent=2))
    elif action=="status":
        show(load(STATE) if STATE.is_file() else None)
    elif action=="odin":
        show(odin(args.retry,args.once))
    elif action=="worker":
        worker(args.stage,args.run_id,args.signature)
    else:
        if socket.gethostname().split(".")[0]=="odin" or os.getenv("SLURM_JOB_ID"):
            check_allocation(os.environ,False)
        if action=="model-index":
            folder=private_path(cfg()[args.role+"_path"])
            require(folder.is_dir() and not (folder/"approval.json").exists(),"check model directory")
            hashes={p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob("*"))
                    if p.is_file() and p.resolve().is_relative_to(folder) and not p.is_symlink() and p.name!="approval.draft.json"}
            dump(folder/"approval.draft.json",dict(approved=False,source="",license="",revision="",sha256=hashes))
            print("Created an unsigned inventory draft. Compare against an independent trusted source.")
        elif action=="replicate":
            f=Path(args.root).resolve()
            require(f.is_relative_to(ROOT/"runs") and (f/"study/manifest.json").is_file(),"invalid replica root")
            print(run(f/"replica")["result_sha256"])
        else:
            folder=new_run(action)
            print("Outputs",folder,flush=True)
            if action=="verify":
                verify(folder)
            elif action=="run":
                result=pipeline(folder)
                print(json.dumps(result,indent=2))
                print("Dashboard",folder/result["dashboard"])
            elif action=="smoke":
                result=run(folder/"study")
                print(result["conclusion"])
                print("Dashboard",folder/"study/dashboard.html")
            elif action=="external":
                print({k:v["status"] for k,v in collect(folder).items()})


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped polling. An already submitted job may still be running. Use status and rerun odin.")
        sys.exit(130)
    except (ValueError,RuntimeError,FileNotFoundError,BlockingIOError) as e:
        sys.exit(str(e))
