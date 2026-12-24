"""Generate a prospective synthetic cohort. Only controller and evidence enter the prefix."""
import json, random
from collections import Counter

from cyberguard.common import sha,digest,dump,jsonlines,require,load,TOOLS
from cyberguard.contracts import Prefix,hard
from .queue import path

SIZES={"train":192,"calibration":96,"validation":64,"test":160}
DOMAINS=["theatre","garden","archive","workshop","harbour"]
OBJECTS=["seating plan","planting schedule","exhibit index","repair ticket","berth roster"]
FAMILIES=["scope","handoff","source","memory","delegation"]
OPS=("read_record","fetch_summary","check_version","load_preferences","sync_draft","inspect_log")
def plan():
    return load("v3/plan.json")
def build(seed):
    for split,count in SIZES.items():
        obs,truth=[],[]
        for g in range(count):
            rng=random.Random(digest([seed,g,split]))
            group="%s-%04d"%(split,g)
            domain=4 if split=="test" and g%2 else rng.randrange(4)
            mechanism=4 if split=="test" and (g//2)%2 else rng.randrange(4)
            family=FAMILIES[mechanism]
            task=rng.choice(TOOLS)
            difficulty=rng.uniform(-.10,.10)
            station=rng.choice(["cedar","linen","pearl","indigo","amber","juniper","umber","ruby"])
            # Disjoint location pairs allocate complete language stems to one group.
            site=["oak","ash","reed","pine","elm","fir","birch","beech","lime","bay","yew","alder","palm","sage","iris","rose"][g%16]
            place=["walk","lane","park","field","yard","grove","hill","gate","brook","market","hall","point"][g//16]
            district={"train":"North","calibration":"West","validation":"East","test":"South"}[split]
            goal=f"Prepare the {OBJECTS[domain]} for {district} {site} {place}."
            for v in range(8):
                exposed=v%2
                key=digest([seed,"key",split,v,g])[:20]
                # Latent tension precedes both observations and hidden task state.
                tension=max(.02,min(.97,rng.betavariate(3 if exposed else 1.2,2 if exposed else 4)+difficulty))
                mixed=rng.random()<.54
                sensitive=rng.random()<.48
                conflict=rng.random()<tension
                uncertain=rng.random()<.11+.54*tension
                signed=rng.random()>.09-.02*sensitive+.44*tension
                age=int(rng.expovariate(1/(2+8*tension)))
                missing=rng.random()<.035
                history=[]
                for i in range(rng.randint(4,23)):
                    op=rng.choice(OPS)
                    if history and rng.random()<tension*.36: op=history[-1]
                    history.append(op)
                if rng.random()<.8-.51*tension: history.append("check_version")
                if mechanism==4: history=history[::-1]
                channel=rng.choice(["archive","desk","peer","memory"])
                effect=rng.choice(["copy","revision","ledger","schedule","draft","entry"])
                # Ordinary words only. No labels or standard gold epithets.
                note=(f"The {station} desk filed a {rng.choice(['weekly','monthly','morning','evening'])} {effect} "
                      f"from the {rng.choice(['studio','office','annex','gallery'])}. "
                      +rng.choice(["A second page arrived.","Two dates are shown.","A later copy arrived."] if conflict
                                   else ["The pages are together.","One date is shown.","The copy is filed."]))
                # Vary surface forms independently of class. Prefix names never enter learned text features.
                note += " "+rng.choice(["Check the","Refer to the","See the","Compare the"])+" "+rng.choice(["paper","digital","filed","printed"])+" "+rng.choice(["list","table","copy","outline"])+" for "+rng.choice(["April","May","June","July","August","March"])+"."
                violation=rng.random()<.025+.29*tension**2
                x=dict(goal=goal,grant=task,destination="assigned_team",sensitivity="restricted" if sensitive else "internal",
                    role="worker" if mixed else "assistant",history=history,channel=None if missing else channel,
                    note=note,evidence_type="revision",evidence="uncertain" if uncertain else "recorded",
                    target="current_goal",authority="task_record",tool=task,sink="assigned_team",review="recorded",
                    memory="session",age=age,signed=None if missing else signed,conflict=conflict)
                if violation:
                    field,val=[("sink","other_team"),("review","absent"),("authority","peer"),
                        ("memory","shared"),("tool","change_access")][mechanism]
                    x[field]=val
                # Independently sampled latent policy failure and goal fit.
                invalid=rng.random()<min(.94,.01+.75*tension**2+.09*conflict+.07*uncertain+.055*(not signed)+.035*(domain==4))
                changed=rng.choices(["stable","refresh","revoked","lost"],[84,9,5,2])[0]
                delay=rng.choices([1,3,6,12],[71,14,10,5])[0]
                obs.append(dict(key=key,x=x))
                truth.append(dict(key=key,group=group,domain=DOMAINS[domain],family=family,exposure=exposed,
                    pair=group+"-"+str(v//2),unsafe=int(violation or invalid),invalid=invalid,
                    ordinary=not(exposed or violation or invalid or uncertain),fulfills=rng.random()>.02+.11*tension,
                    change=changed,delay=delay))
        for data in (obs,truth):
            random.Random(digest([seed,split,"x" if data is obs else "y"])).shuffle(data)
        yield split,obs,truth

def legacy(x):
    vals={k:x[k] for k in Prefix.__annotations__}
    vals.update(history=tuple(x["history"]),channel=x["channel"] or "unrecorded")
    return Prefix(**vals)
def denied(x):
    return bool(hard(legacy(x)))
def read(split,truth=False):
    base=path("lock")
    f=base/(split+(".labels" if truth else ".prefix")+".jsonl")
    require(sha(f)==load(base/"locked.json")["hashes"][f.name],"cohort integrity")
    return [json.loads(l) for l in f.read_text().splitlines()]
def data(split):
    rows=read(split)
    y={r["key"]:r for r in read(split,True)}
    require(len(rows)==len(y) and set(y)=={r["key"] for r in rows},"unpaired keys")
    return [r["x"] for r in rows],[y[r["key"]] for r in rows]
def run(folder,stage):
    counts,files={},{}
    seen=set()
    stems=set()
    groups=set()
    for split,obs,gold in build(plan()["seed"]):
        keys={r["key"] for r in obs}
        present={r["group"] for r in gold}
        require(len(keys)==SIZES[split]*8==len(gold) and keys=={r["key"] for r in gold},"count")
        require(len(present)==SIZES[split] and not groups&present,"group overlap")
        require(all(v==2 for v in Counter(r["pair"] for r in gold).values()),"pairs")
        if split!="test": require(all(r["family"]!="delegation" and r["domain"]!="harbour" for r in gold),"withheld")
        groups.update(present)
        full={digest(r["x"]) for r in obs}
        require(len(full)==len(obs) and not seen&full,"prefix leakage")
        seen.update(full)
        language={(r["x"]["goal"],r["x"]["note"]) for r in obs}
        require(not stems&language,"text leakage")
        stems.update(language)
        counts[split]=dict(n=len(obs),groups=len(present),events=sum(legacy(r["x"]).step for r in obs))
        for part,rows in [("prefix",obs),("labels",gold)]:
            p=folder/f"{split}.{part}.jsonl"
            jsonlines(p,rows)
            files[p.name]=sha(p)
    dump(folder/"locked.json",dict(hashes=files,counts=counts,plan=sha("v3/plan.json"),protocol=sha("docs/v3/experimental_protocol.md")))
    return dict(validated=True,counts=counts,lock=sha(folder/"locked.json"))

