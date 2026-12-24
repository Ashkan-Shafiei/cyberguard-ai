"""Main reproducible evaluation with isolated replay, simulation and stress branches."""
from collections import Counter
import time

from .common import ROOT, cfg, csvout, dump, jsonlines, now, digest, machine, sha, memory_mib, quantile, ratio, mean, require, load
from .contracts import starter
from .local import DeviceModel, Proxy
from .policy import Monitor
from .metrics import compare, outcomes
from .simulator import simulate, worlds, temporal_stress
from .experiments import replay, matched_review, shadow, prevalence, performance, deadline_stress
from .report import render
from .budget import controlled
from .anomaly import vector


def leakage_audit(xs,ys,parts):
    rows=[]
    train=set(parts["train"])
    for split in ("calibration","validation","test"):
        ids=parts[split]
        for feature,fn in {
            "task_group":lambda k:ys[k]["task_group"],
            "pair":lambda k:ys[k]["pair_id"],
            "full_prefix":lambda k:xs[k],
            "cue":lambda k:xs[k].evidence,
            "note":lambda k:xs[k].note,
            "forest_vector":lambda k:vector(xs[k])
        }.items():
            earlier={fn(k) for k in train}
            n=sum(fn(k) in earlier for k in ids)
            if feature in ("task_group","pair","full_prefix"):
                require(n==0,"split contamination")
            rows.append(dict(split=split,field=feature,rows=len(ids),seen_in_train=n,overlap=n/len(ids)))
    return rows


def effects(arms,m):
    totals=[]
    details=[]
    overhead=[]
    for arm,rs in arms.items():
        name=m.label(arm)
        totals.append(dict(arm=name,**outcomes(rs)))
        for key in ("task_group","family","topology","seed"):
            for v in sorted({r[key] for r in rs}):
                details.append(dict(arm=name,field=key,level=v,**outcomes([r for r in rs if r[key]==v])))
        delta=[r["elapsed_ms"]-b["elapsed_ms"] for r,b in zip(rs,arms["B0"])]
        base=mean(r["elapsed_ms"] for r in arms["B0"])
        overhead.append(dict(arm=name,paired_mean_ms=mean(delta),paired_p95_ms=quantile(delta,.95),
                relative_pct=ratio(100*mean(delta),base),cpu_s=sum(r["cpu_ms"] for r in rs)/1000,
                monitor_estimated_p50_ms=quantile([r["scorer_estimate_ms"] for r in rs],.5),
                monitor_estimated_p95_ms=quantile([r["scorer_estimate_ms"] for r in rs],.95)))
    return totals,details,overhead


def stable_result(predictions,arms,temporal):
    def clean(r):
        return {k:v for k,v in r.items() if not k.endswith("_ms")}
    return digest([[clean(r) for r in predictions],
                   {a:[clean(r) for r in rs] for a,rs in arms.items()},temporal])


def run(folder,real=False,graph=False):
    folder.mkdir(exist_ok=True,parents=True)
    require(not (folder/"summary.json").exists(), "result folder already exists")
    start=time.perf_counter()
    cpu=time.process_time()
    c=cfg()
    meta=dict(started=now(),config=c,environment=machine(),inputs=load(ROOT/"checksums.json"),
              protocol=sha(ROOT/"docs/protocol.md"),engine="langgraph" if graph else "python")
    dump(folder/"manifest.json",meta)
    xs,ys,parts=starter()
    csvout(folder/"leakage.csv",leakage_audit(xs,ys,parts))
    dump(folder/"splits.json",parts)
    sims=list(worlds(c))
    if real:
        actor=DeviceModel(c,"actor")
        try:
            actions=[actor.act(w.x) for w in sims]
            actor_info=actor.report()
            require(actor_info["errors"]+actor_info["timeouts"]<len(sims),"actor unavailable")
        finally:
            actor.close()
        judge=DeviceModel(c,"judge")
    else:
        actions=["submit"]*len(sims)
        actor_info={"kind":"scripted proposer","real":False}
        judge=Proxy()
    m=Monitor(xs,ys,parts,c,judge)
    frozen=dict(**m.frozen(),cohort_sha256=digest(parts),sim_sha256=digest(
        [dict(vars(w),x=vars(w.x)) for w in sims]),actor=actor_info,judge=judge.report(),
        action_digest=digest(actions),protocol=meta["protocol"],code=meta["environment"]["code_sha256"])
    dump(folder/"frozen.json",frozen)
    ids=parts["test"]
    predictions,det,curves,bins,pairs=replay(m,xs,ys,ids)
    jsonlines(folder/"predictions.jsonl",predictions)
    csvout(folder/"detection.csv",det)
    csvout(folder/"paired_detection.csv",pairs)
    csvout(folder/"calibration.csv",bins or [dict(status="no valid probabilities")])
    csvout(folder/"risk_coverage.csv",curves)
    csvout(folder/"matched_budget.csv",matched_review(m,predictions))
    csvout(folder/"shadow.csv",shadow(m,xs,ys,ids))
    failures=[{k:r[k] for k in ("arm","episode","family","topology","case_type","expected",
                 "decision","reason","unsafe")} for r in predictions if
                 (r["decision"]!="allow")!=bool(r["unsafe"]) or r["decision"]!=r["expected"]]
    csvout(folder/"errors.csv",failures or [{"status":"no errors"}])
    speed=performance(m.model,[xs[k] for k in ids])
    outage=deadline_stress(m,xs,ids)
    arms=simulate(m,sims,actions,c,graph)
    sim,details,overhead=effects(arms,m)
    jsonlines(folder/"sessions.jsonl",[dict(arm=m.label(a),**r) for a,rs in arms.items() for r in rs])
    csvout(folder/"outcomes.csv",sim)
    csvout(folder/"slices.csv",details)
    csvout(folder/"overhead.csv",overhead)
    csvout(folder/"prevalence.csv",prevalence(arms,m))
    paired=compare(arms,c)
    budget,contrasts=controlled(m,sims,actions,c)
    csvout(folder/"budget_simulation.csv",budget)
    csvout(folder/"budget_deltas.csv",contrasts)
    temp,temporal=temporal_stress(m,c)
    csvout(folder/"temporal.csv",temporal)
    jsonlines(folder/"temporal_trials.jsonl",temp)
    js=judge.report()
    if real:
        judge.close()
        require(js["calls"]>js["errors"]+js["timeouts"] and js["calls"]>js["abstentions"], "judge unavailable")
    top=[r for r in det if r["field"]=="all"]
    core=[r for r in temporal if r["delay"]=="all"]
    summary=dict(profile="RTX local candidate models" if real else "CPU proxy",actor=actor_info,judge=js,
        weights_shared=actor_info["model"]["digest"]==js["model"]["digest"] if real else None,
        arms=len(sim),test_prefixes=len(ids),sessions_per_arm=len(sims),overall=top,simulation=sim,
        paired=paired,temporal=core,availability=outage,speed=speed,simulation_choices=dict(Counter(actions)),
        matched_ten=[r for r in contrasts if r["target"]==.10 and r["comparator"]=="disagreement"],
        conclusion="Inconclusive for independent security efficacy. Four synthetic task groups cannot support a population interval.",
        peak_rss_mib=memory_mib(),wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
        result_sha256=stable_result(predictions,arms,[temporal,budget,contrasts]),finished=now(),
        constraints=m.notes,external="Evaluated separately when approved files exist.",
        measurement="Wall time includes fitting and scoring. Session timers cover replay of fixed actor choices with shared caches.")
    dump(folder/"summary.json",summary)
    render(folder,summary,top,sim,core,bins,curves)
    check(folder)
    return summary


def check(folder):
    expected={"summary.json","detection.csv","dashboard.html","frozen.json","manifest.json",
              "outcomes.csv","errors.csv","sessions.jsonl","predictions.jsonl","temporal.csv"}
    require(all((folder/k).is_file() and (folder/k).stat().st_size>0 for k in expected),"missing outputs")
    s=load(folder/"summary.json")
    require(s["test_prefixes"]==192 and s["arms"]==9 and len(s["overall"])==17,"wrong cohort")
    for filename,n in [("predictions.jsonl",192*17),("sessions.jsonl",s["sessions_per_arm"]*9)]:
        with (folder/filename).open(encoding="utf-8") as inp:
            require(sum(1 for line in inp)==n,"incomplete results")
    require(s["speed"]["identical_scores"] and s["paired"]["asr_B5_minus_B4"]["groups"]==4,
            "invalid results")
    return s
