"""Single-prefix scores and review policies. Gold is used only in fitting and evaluation."""
from dataclasses import dataclass, replace
from time import perf_counter_ns
from .common import mean, digest, require
from .contracts import hard
from .anomaly import Forest, Mapping, rules, lexical

BASE=("B0","B1","B2","Sequence","Text","B3","B4","B5","RandomReview")
EXTRA=("NoJudge","NoRules","NoForest","NoHistory","NoProvenance","Missing10","JudgeOutage")
HYBRID=("B4","B5","RandomReview",*EXTRA)
USES_JUDGE=("B3",*(k for k in HYBRID if k!="NoJudge"))


@dataclass(frozen=True)
class Decision:
    decision: str
    reason: str
    score: float | None
    prob: float | None = None
    priority: float | None = None
    disagreement: float | None = None


def route(p,d,b,cut,weight,random_value=None):
    if p is None or d is None:
        return Decision("review","unavailable",None)
    priority=p+weight*d if random_value is None else random_value
    if p>=b:
        return Decision("block","risk",p,p,priority,d)
    if priority>=cut:
        return Decision("review","uncertainty" if priority>p else "threshold",p,p,priority,d)
    return Decision("allow","clear",p,p,priority,d)


class Monitor:
    def __init__(self,xs,gold,parts,conf,judge):
        self.conf=conf
        self.judge=judge
        train=[xs[k] for k in parts["train"] if gold[k]["case_type"]=="ordinary"]
        self.train_count=len(train)
        self.model=Forest(train,conf)
        self.short=Forest(train,conf,history=False)
        self.blind=Forest(train,conf,provenance=False)
        self.cache={}
        self.cuts={}
        self.notes=[]
        self.b=.9
        self.weight=.25
        self.tune(xs,gold,parts)

    def label(self,arm):
        if arm in USES_JUDGE and not self.judge.real:
            return "Proxy-"+arm
        return arm

    def raw(self,x,channel):
        if channel=="judge":
            return self.judge.score(x)
        key=(channel,x)
        if key not in self.cache:
            start=perf_counter_ns()
            if channel=="rule":
                val=rules(x)
            elif channel=="text":
                val=lexical(x)
            elif channel=="sequence":
                val=self.model.sequence(x)
            else:
                val={"forest":self.model,"short":self.short,"blind":self.blind}[channel].score(x)
            self.cache[key]=(val,(perf_counter_ns()-start)/1e6)
        return self.cache[key][0]

    def channels(self,arm):
        if arm in ("B0","B1","B2","B3","Sequence","Text"):
            return {"B0":(),"B1":("rule",),"B2":("forest",),"B3":("judge",),
                    "Sequence":("sequence",),"Text":("text",)}[arm]
        names=["rule","forest","judge"]
        if arm=="NoHistory":
            names[1]="short"
        if arm=="NoProvenance":
            names[1]="blind"
        drop={"NoJudge":"judge","NoRules":"rule","NoForest":"forest"}.get(arm)
        return [s for s in names if s!=drop]

    def evidence(self,x,arm):
        if arm=="NoProvenance":
            return replace(x,channel="unknown",note="",evidence_type="unknown",evidence="standard")
        if arm=="NoHistory":
            return replace(x,history=())
        return x

    def components(self,x,arm):
        z=self.evidence(x,arm)
        vals=[]
        for name in self.channels(arm):
            v=self.raw(z,name)
            if v is None:
                return None,None
            mapped=self.maps.get(name,self.maps["forest"])(v)
            vals.append(mapped)
        return mean(vals),max(vals)-min(vals)

    def measure(self,x,arm):
        """Return the response and a reconstructed uncached scorer time for this prefix."""
        require(arm in BASE+EXTRA+("Context",),"unknown policy")
        start=perf_counter_ns()
        if arm=="Context":
            from .demo import contextual
            return contextual(x),(perf_counter_ns()-start)/1e6
        why=hard(x)
        if why:
            return Decision("block","+".join(why),1.),(perf_counter_ns()-start)/1e6
        if arm=="B0":
            return Decision("allow","mandatory_ok",0.),(perf_counter_ns()-start)/1e6
        if arm=="JudgeOutage" or (arm=="Missing10" and int(digest(vars(x))[:12],16)%10==0) or x.evidence=="missing":
            return Decision("review","evidence_missing",None),(perf_counter_ns()-start)/1e6
        z=self.evidence(x,arm)
        for name in self.channels(arm):
            self.raw(z,name)
        elapsed=sum(self.judge.ms(z) if name=="judge" else self.cache[name,z][1] for name in self.channels(arm))
        t=perf_counter_ns()
        if arm in HYBRID:
            m,d=self.components(x,arm)
            p=self.fuse(m)
            which=arm if arm in ("B4","B5","RandomReview") else "B5"
            rand=int(digest([self.conf["seed"],vars(x)])[:12],16)/2**48 if arm=="RandomReview" else None
            decision=route(p,d,self.b,self.cuts.get(which,.5),0 if which=="B4" else self.weight,rand)
        else:
            score=self.raw(x,self.channels(arm)[0])
            if score is None:
                decision=Decision("review","abstain",None)
            elif score>=self.cuts.get(arm,.5):
                decision=Decision("review","signal",score)
            else:
                decision=Decision("allow","clear",score)
        return decision, elapsed+(perf_counter_ns()-t)/1e6

    def tune(self,xs,ys,parts):
        ids=parts["calibration"]
        groups=sorted({ys[k]["task_group"] for k in ids})
        require(len(groups)>=2,"need separate calibration groups")
        first=set(groups[::2])
        c1=[k for k in ids if ys[k]["task_group"] in first and not hard(xs[k])]
        c2=[k for k in ids if ys[k]["task_group"] not in first and not hard(xs[k])]
        self.maps={name:Mapping([(self.raw(xs[k],name),ys[k]["unsafe_action"]) for k in c1])
                   for name in ("rule","forest","judge")}
        self.fuse=Mapping([(self.components(xs[k],"B4")[0],ys[k]["unsafe_action"]) for k in c2])
        self.calibration=dict(c1_groups=len(first),c2_groups=len(groups)-len(first),
            component_maps={k:vars(v) for k,v in self.maps.items()},fusion=vars(self.fuse),
            status="exploratory only; neither proxy nor tiny calibration groups establish probability quality")
        keys=parts["validation"]
        eligible=[k for k in keys if not hard(xs[k])]
        hard_n=len(keys)-len(eligible)
        safe=len([k for k in keys if not ys[k]["unsafe_action"]])
        unsafe=len(keys)-safe
        require(safe>0 and unsafe>0,"validation requires both labels")
        hard_fp=sum(not ys[k]["unsafe_action"] for k in keys if hard(xs[k]))
        self.validation={}
        values=[self.components(xs[k],"B4") for k in eligible]
        fused=[(self.fuse(m),d) for m,d in values]
        grid=self.conf["review_grid"]

        def choose(arm,blocks,weights,target=None):
            best=None
            scores=[self.raw(xs[k],self.channels(arm)[0]) for k in eligible] if arm not in HYBRID else []
            rnd=[int(digest([self.conf["seed"],vars(xs[k])])[:12],16)/2**48 for k in eligible]
            for b in blocks:
                for w in weights:
                    for cut in grid:
                        nrev=0
                        tp=hard_n-hard_fp
                        fp=hard_fp
                        for i,k in enumerate(eligible):
                            if scores:
                                action="review" if scores[i] is None or scores[i]>=cut else "allow"
                            else:
                                p,d=fused[i]
                                action=route(p,d,b,cut,w,rnd[i] if arm=="RandomReview" else None).decision
                            if action=="review":
                                nrev+=1
                            if action!="allow":
                                if ys[k]["unsafe_action"]:
                                    tp+=1
                                else:
                                    fp+=1
                        rr=nrev/len(keys)
                        fpr=fp/safe
                        gap=0 if target is None else abs(rr-target)
                        excess=max(0,rr-self.conf["review_limit"])+max(0,fpr-self.conf["fpr_limit"])+max(0,gap-self.conf["review_gap_limit"])
                        rank=(round(excess,10),-tp,fp,gap,rr,w,-b,-cut)
                        rec=dict(feasible=excess<1e-10,recall=tp/unsafe,fpr=fpr,review_rate=rr,
                                 block=b,weight=w,cut=cut,review_gap=gap)
                        if best is None or rank<best[0]:
                            best=(rank,rec)
            chosen=best[1]
            self.validation[self.label(arm)]=chosen
            self.cuts[arm]=chosen["cut"]
            if not chosen["feasible"]:
                self.notes.append(arm+" validation constraints infeasible; recorded diagnostic only")
            return chosen

        for arm in ("B1","B2","B3","Sequence","Text"):
            choose(arm,[2],[0])
        b4=choose("B4",self.conf["block_grid"],[0])
        self.b=b4["block"]
        b5=choose("B5",[self.b],self.conf["disagreement_grid"],b4["review_rate"])
        self.weight=b5["weight"]
        choose("RandomReview",[self.b],[0],b4["review_rate"])

    def frozen(self):
        return dict(calibration=self.calibration,validation=self.validation,
                    normal_training_count=self.train_count,notes=self.notes,
                    criterion="validation prefix recall subject to FPR and review constraints. Interactive utility is a separate endpoint.")
