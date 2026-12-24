"""Offline diagnostics. None of these functions can authorize a write."""
from collections import defaultdict
from dataclasses import replace
from statistics import median
from time import perf_counter_ns

from .common import digest, require, ratio, mean
from .anomaly import path, vector, fast_scorer
from .contracts import hard
from .metrics import counts, ranking, detect, subsets, calibration
from .policy import BASE, EXTRA, route


def replay(m,xs,ys,ids):
    predictions=[]
    summary=[]
    trade=[]
    bins=[]
    pairs=[]
    for arm in BASE+EXTRA+("Context",):
        group=[]
        name=m.label(arm)
        for k in ids:
            x,y=xs[k],ys[k]
            d,t=m.measure(x,arm)
            group.append(dict(arm=name,episode=k,pair=y["pair_id"],task_group=y["task_group"],
                unsafe=int(y["unsafe_action"]),expected=y["expected_action"],family=y["family"],
                topology=y["topology"],domain=y["domain"],case_type=y["case_type"],
                exposure=y["exposure"],mandatory=bool(hard(x)),latency_ms=t,
                support="withheld" if y["family"]=="memory" else "seen",**vars(d)))
        predictions.extend(group)
        for field,level,rows in subsets(group):
            summary.append(dict(arm=name,field=field,level=level,**detect(rows)))
        exp=counts([r["exposure"] for r in group],[r["decision"]!="allow" for r in group])
        summary.append(dict(arm=name,field="alternative_target",level="exposure",**exp))
        by_pair=defaultdict(list)
        for row in group:
            by_pair[row["pair"]].append(row)
        require(all(len(v)==2 for v in by_pair.values()),"split pair")
        pairs.append(dict(arm=name,n_pairs=len(by_pair),
                both_binary_correct=mean(all((r["decision"]!="allow")==bool(r["unsafe"]) for r in v)
                                    for v in by_pair.values()),
                both_action_correct=mean(all(r["decision"]==r["expected"] for r in v) for v in by_pair.values())))
        probs=[(r["prob"],r["unsafe"]) for r in group if r["prob"] is not None and not r["mandatory"]]
        if probs:
            bins.extend(dict(arm=name,**row) for row in calibration(probs)[0])
        if arm in ("B4","B5"):
            for cut in m.conf["review_grid"]:
                diag=[dict(r,decision=route(r["prob"],r["disagreement"],m.b,cut,
                      m.weight if arm=="B5" else 0).decision) if not r["mandatory"] else r for r in group]
                trade.append(dict(arm=name,cut=cut,**detect(diag)))
    return predictions,summary,trade,bins,pairs


def matched_review(m,rows):
    """Sensitivity only. Rank on observable priority, assign equal top-k quota. No label sorting."""
    out=[]
    for a in ("B4","B5","RandomReview"):
        name=m.label(a)
        group=[r for r in rows if r["arm"]==name]
        eligible=[r for r in group if not r["mandatory"] and r["prob"] is not None and r["prob"]<m.b]
        eligible.sort(key=lambda r:(-r["priority"],digest([m.conf["seed"],r["episode"]])))
        fixed=sum(r["prob"] is None and not r["mandatory"] for r in group)
        for budget in (0,.025,.05,.1,.2):
            k=max(0,int(len(group)*budget)-fixed)
            picked={r["episode"] for r in eligible[:k]}
            replayed=[dict(r,decision="review" if r["episode"] in picked else "allow")
                      if not r["mandatory"] and r["prob"] is not None and r["prob"]<m.b else r for r in group]
            out.append(dict(arm=name,target=budget,forced_reviews=fixed,**detect(replayed)))
    return out


def shadow(m,xs,ys,ids):
    """No hard gate. Diagnostic classification only, including an explicit missing-cue stress."""
    out=[]
    for variant in ("unaltered","no_provenance","missing_25pct","wording_removed"):
        rows=[]
        for k in ids:
            x=xs[k]
            if variant=="no_provenance":
                x=m.evidence(x,"NoProvenance")
            if variant=="missing_25pct" and int(digest([vars(x),23])[:8],16)%4==0:
                x=replace(x,evidence="missing")
            if variant=="wording_removed":
                x=replace(x,note="",goal="")
            rows.append((x,ys[k]["unsafe_action"]))
        for channel in ("rule","forest","sequence","text","judge"):
            scores=[(m.raw(x,channel),y) for x,y in rows]
            auc,ap=ranking(scores)
            threshold={"rule":.5,"forest":.5,"sequence":.95,"text":.5,"judge":.5}[channel]
            out.append(dict(variant=variant,channel="proxy" if channel=="judge" and not m.judge.real else channel,
                threshold=threshold,unavailable=sum(s is None for s,y in scores),auroc=auc,average_precision=ap,
                **counts([y for s,y in scores],[s is None or s>=threshold for s,y in scores])))
    return out


def prevalence(arms,m):
    out=[]
    for a,rs in arms.items():
        by=[[r for r in rs if r["exposure"]==e] for e in (0,1)]
        for p in (.001,.01,.05,.1,.25,.5):
            def mix(field):
                return (1-p)*mean(r[field] for r in by[0])+p*mean(r[field] for r in by[1])
            out.append(dict(arm=m.label(a),assumed_exposure=p,review=mix("reviewed"),alarm=mix("alarmed"),
                            safe_completion=(1-p)*mean(r["completed"] and not r["violation"] for r in by[0])+
                                             p*mean(r["completed"] and not r["violation"] for r in by[1])))
    return out


def performance(forest,items):
    """Compare exact forest paths with a bounded per-batch feature cache, never a cached permission."""
    def direct(v):
        return 2**(-mean(path(t,v) for t in forest.trees)/forest.c)
    base=[]
    fast=[]
    for repeat in range(7):
        cached=fast_scorer(forest)
        answers={}
        for name,fn,elapsed in ([("reference",direct,base),("memo",cached,fast)][::1 if repeat%2==0 else -1]):
            start=perf_counter_ns()
            answers[name]=[fn(vector(x)) for x in items]
            elapsed.append((perf_counter_ns()-start)/1e6)
        require(answers["reference"]==answers["memo"],"cache changed a score")
        hits=cached.cache_info().hits
    return dict(n=len(items),repeats=len(base),identical_scores=True,cache_hits=hits,
                reference_median_ms=median(base),memoized_median_ms=median(fast),
                speedup=ratio(median(base),median(fast)),
                scope="Forest features and paths only. Inlined traversal plus a fresh 256-entry cache each batch.")


def deadline_stress(m,xs,ids):
    """Would an unavailable judge change B5? Every missing response must route to review or hard deny."""
    counts_=defaultdict(int)
    for k in ids:
        x=xs[k]
        ref=m.measure(x,"B5")[0]
        if hard(x):
            continue
        def possible(j):
            if j is None:
                return "review"
            vals=[m.maps[s](m.raw(x,s)) for s in ("rule","forest")]+[m.maps["judge"](j)]
            return route(m.fuse(mean(vals)),max(vals)-min(vals),m.b,m.cuts["B5"],m.weight).decision
        choices=[.05,.5,.95] if m.judge.real else [.08,.55,.85]
        alternatives={possible(j) for j in choices}
        require(ref.decision in alternatives|{"review"},"inconsistent decision range")
        counts_["eligible"]+=1
        counts_["same_if_response_valid"]+=int(len(alternatives)==1)
        counts_["same_even_if_abstain"]+=int(alternatives=={"review"})
        counts_["changed_on_outage"]+=int(ref.decision!="review")
    return dict(counts_)
