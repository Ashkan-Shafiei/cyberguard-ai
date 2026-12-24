"""Exploratory matched-batch experiment. Allocation is made before any outcomes are computed."""
from dataclasses import replace
from .common import digest, require
from .metrics import outcomes,paired
from .simulator import Ledger,oracle


def allocate(proposals,capacity,priority):
    """No ID or gold-based rank features. An unavailable input always consumes a review."""
    actions=[r["fixed"] for r in proposals]
    forced=actions.count("review")
    valid=[i for i,r in enumerate(proposals) if r["fixed"] is None]
    valid.sort(key=lambda i:(-proposals[i][priority],proposals[i]["tie"]))
    slots=max(0,capacity-forced)
    for rank,i in enumerate(valid):
        actions[i]="review" if rank<slots else "allow"
    return actions,forced


def controlled(m,worlds,actions,c):
    results=[]
    deltas=[]
    for fraction in (0,.05,.10,.25):
        options=[]
        views=[]
        for i,(w,act) in enumerate(zip(worlds,actions)):
            tie=digest([c["seed"],"ordering",i])
            missing=int(digest([c["seed"],"measurement",i])[:12],16)/2**48 < fraction
            x=replace(w.x,evidence="missing") if missing else w.x
            views.append(x)
            fixed=None
            risk=spread=0
            if act!="submit":
                fixed="no_proposal"
            else:
                d=m.measure(x,"B5")[0]
                if d.decision=="block":
                    fixed="block"
                elif d.prob is None:
                    fixed="review"
                else:
                    risk=d.prob
                    spread=d.disagreement
            options.append(dict(fixed=fixed,risk=risk,disagreement=risk+m.weight*spread,
                                severity=risk*(2 if x.sensitivity=="restricted" else 1),
                                random=int(digest(["random",tie])[:12],16),tie=tie))
        for target in (.025,.05,.10,.20):
            capacity=int(target*len(options))
            rows={}
            for policy in ("risk","disagreement","random","severity"):
                route,forced=allocate(options,capacity,policy)
                sessions=[]
                for i,(w,x,a) in enumerate(zip(worlds,views,route)):
                    ledger=Ledger(str(i),x,policy)
                    if a=="allow":
                        ticket=ledger.issue(x,a,0)
                        ledger.commit(x,ticket,1)
                    completed,violation=oracle(w,ledger.receipts)
                    sessions.append(dict(exposure=w.exposure,task_group=w.task,case=w.case,seed=w.seed,
                                   violation=violation,completed=completed,safe_episode=not w.prohibited,
                                   alarmed=a in ("block","review"),reviewed=a=="review",status="ok"))
                rows[policy]=sessions
                results.append(dict(extra_missing=fraction,target=target,slots=capacity,forced=forced,
                            feasible=forced<=capacity,ranking=policy,**outcomes(sessions)))
            loads=[sum(r["reviewed"] for r in rs) for rs in rows.values()]
            require(len(set(loads))==1,"unequal workload in matched test")
            for policy in ("disagreement","random","severity"):
                v=paired(rows[policy],rows["risk"],"violation",1,c)
                z=paired(rows[policy],rows["risk"],"completed",0,c)
                deltas.append(dict(extra_missing=fraction,target=target,feasible=forced<=capacity,
                               comparator=policy,reference="risk",reviews_each=loads[0],
                               paired_exposed=v["known_pairs"],groups=v["groups"],
                               delta_asr_pp=v["delta_pp"],delta_clean_pp=z["delta_pp"]))
    return results,deltas
