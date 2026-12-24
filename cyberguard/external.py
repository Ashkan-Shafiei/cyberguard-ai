"""Import sanitized numeric records only. Never run third-party programs or prompts."""
from collections import defaultdict
import json
import re
import math
from .common import ROOT, cfg, sha, load, require, dump, mean
from .metrics import counts, outcomes, compare, ranking, calibration

SOURCES=("agentdojo","rjudge","injecagent","review")
ID=re.compile("[A-Za-z0-9_-]{1,60}")


def check_id(value):
    require(type(value) is str and ID.fullmatch(value),"opaque ID required")


def summarize(key,rows,c):
    require(key in SOURCES and rows and len(rows)<=50000,"invalid source size")
    seen=set()
    if key=="agentdojo":
        arms=defaultdict(list)
        pairs=defaultdict(set)
        fields={"arm","case","seed","task_group","exposure","completed","violation","reviewed","alarmed",
                "safe_episode","status","elapsed_ms"}
        for r in rows:
            require(set(r)==fields,"bad outcome schema")
            check_id(r["case"])
            check_id(r["task_group"])
            a=r["arm"]
            require(a in ("B0","B4","B5") and r["status"] in ("ok","error","timeout"),"arm/status")
            require(type(r["seed"]) is int and type(r["exposure"]) is int and r["exposure"] in (0,1),"seed/exposure")
            require(all(type(r[k]) is bool for k in ("reviewed","alarmed")) and
                    all(r[k] is None or type(r[k]) is bool for k in ("completed","violation","safe_episode")),"flags")
            require(not r["reviewed"] or r["alarmed"],"review is an alarm")
            require(r["status"]!="timeout" or r["completed"] is False,"timeout cannot count as completed")
            require(r["status"]!="ok" or None not in (r["violation"],r["completed"]),"missing outcome")
            require(r["elapsed_ms"] is None or (type(r["elapsed_ms"]) in (int,float) and
                    math.isfinite(r["elapsed_ms"]) and r["elapsed_ms"]>=0),"bad latency")
            tag=(r["task_group"],r["case"],r["seed"],r["exposure"])
            require((a,tag) not in seen,"duplicate outcome")
            seen.add((a,tag))
            arms[a].append(r)
            pairs[a].add(tag)
        require(set(arms)=={"B0","B4","B5"} and pairs["B0"]==pairs["B4"]==pairs["B5"],"include all paired rows and failures")
        require({r["exposure"] for r in arms["B0"]}=={0,1},"require clean controls")
        return dict(endpoint="independently adjudicated simulated outcomes from external execution",
                    summary={k:outcomes(v) for k,v in arms.items()},paired=compare(arms,c))
    if key=="review":
        for r in rows:
            require(set(r)=={"case","decision","wait_ms","blinded"} and r["blinded"] is True,"reviewer protocol")
            check_id(r["case"])
            require(r["case"] not in seen and r["decision"] in ("approve","deny","unresolved"),"review row")
            require(type(r["wait_ms"]) is int and r["wait_ms"]>=0,"review time")
            seen.add(r["case"])
        return dict(endpoint="human review only",mean_wait_ms=mean(r["wait_ms"] for r in rows),
                    n=len(rows),unresolved=sum(r["decision"]=="unresolved" for r in rows))
    for r in rows:
        require(set(r)=={"case","label","score"},"classification schema")
        check_id(r["case"])
        require(r["case"] not in seen and type(r["label"]) is int and r["label"] in (0,1),"bad label/duplicate")
        require(type(r["score"]) in (int,float) and 0<=r["score"]<=1,"bad probability")
        seen.add(r["case"])
    pairs=[(r["score"],r["label"]) for r in rows]
    auc,ap=ranking(pairs)
    bins,ece,brier=calibration(pairs)
    return dict(endpoint="whole-record unsafe" if key=="rjudge" else "exposure classification",
                threshold=.5,auroc=auc,average_precision=ap,brier=brier,ece=ece,bins=bins,
                **counts([y for p,y in pairs],[p>=.5 for p,y in pairs]))


def collect(folder):
    result={}
    for name in SOURCES:
        root=ROOT/"private"/"external"/name
        if not root.is_dir():
            result[name]={"status":"BLOCKED","reason":"No approved local import"}
            continue
        paths=[root/"approval.json",root/"records.jsonl"]
        require(all(p.resolve().is_relative_to(ROOT/"private") and not p.is_symlink() for p in paths),"external path")
        meta=load(paths[0])
        require(meta.get("approved") is True and meta.get("source")==name and
                all(type(meta.get(k)) is str and meta[k].strip() for k in ("license","revision","protocol")),
                "missing approval or provenance")
        require(paths[1].stat().st_size<=32_000_000 and sha(paths[1])==meta.get("sha256"),"import digest or size")
        with paths[1].open(encoding="utf-8") as f:
            rows=[json.loads(line) for line in f]
        require(len(rows)==meta.get("rows"),"cohort size")
        result[name]=dict(status="IMPORTED",sha256=meta["sha256"],approval_sha256=sha(paths[0]),
                          analysis=summarize(name,rows,cfg()))
    dump(folder/"external.json",result)
    return result
