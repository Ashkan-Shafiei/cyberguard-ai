"""Reference isolation forest and smoothed transition baseline. No third-party ML required."""
import math
import random
from collections import Counter
from functools import lru_cache
from .common import TOOLS, CHANNELS, VERIFIED, UNCERTAIN, mean, require
from .contracts import hard


def vector(x, history=True, provenance=True):
    ops = x.history if history else ()
    ordered = ("read_record","fetch_summary","load_preferences","check_version")
    return tuple(map(float,[
        len(ops), len(set(ops)), len(ops)-len(set(ops)), x.role=="worker",
        x.sensitivity=="restricted", x.grant!=x.tool, x.destination!=x.sink,
        x.review!="recorded", x.memory!="session",
        *(x.tool==t for t in TOOLS),
        *(op in ops for op in ordered), *(ops[-1:]==(op,) for op in ordered),
        *(provenance and x.channel==s for s in CHANNELS),
        provenance and x.evidence!="standard", provenance and x.authority!="task_record",
        x.target!="current_goal", len(x.note.split()) if provenance else 0
    ]))


def expected(n):
    if n <= 1:
        return 0.
    return 2*sum(1/i for i in range(1,n)) - 2*(n-1)/n


def grow(rows, depth, rng):
    n = len(rows)
    if depth<=0 or n<=1:
        return expected(n)
    dims = list(range(len(rows[0])))
    rng.shuffle(dims)
    for j in dims:
        col = [r[j] for r in rows]
        lo, hi = min(col), max(col)
        if hi>lo:
            pivot = lo+(hi-lo)*rng.random()
            if pivot>=hi:
                pivot=lo
            a=[r for r in rows if r[j]<=pivot]
            b=[r for r in rows if r[j]>pivot]
            return (j,pivot,grow(a,depth-1,rng),grow(b,depth-1,rng))
    return expected(n)


def path(tree, row):
    length=0
    while isinstance(tree,tuple):
        j,pivot,left,right=tree
        tree=left if row[j]<=pivot else right
        length+=1
    return length+tree


def fast_scorer(forest):
    """Bounded numeric cache local to one fitted model. Never cache an authorization."""
    trees,c=forest.trees,forest.c
    @lru_cache(maxsize=256)
    def compact(v):
        lengths=[]
        for node in trees:
            depth=0
            while type(node) is tuple:
                j,threshold,left,right=node
                node=left if v[j]<=threshold else right
                depth+=1
            lengths.append(depth+node)
        return 2**(-(sum(lengths)/len(lengths))/c)
    return compact


def tokens(x):
    return ("BEGIN",x.role,*x.history,x.channel,x.tool,"END")


class Forest:
    def __init__(self, examples, config, history=True, provenance=True):
        self.history,self.provenance=history,provenance
        rows=[vector(x,history,provenance) for x in examples]
        n=min(len(rows),config["subsample"])
        require(n>=4, "insufficient ordinary training data")
        rng=random.Random(config["seed"])
        self.trees=[grow(rng.sample(rows,n), math.ceil(math.log2(n)),rng)
                    for _ in range(config["trees"])]
        self.c=expected(n)
        self.cached=fast_scorer(self)
        self.count,self.total=Counter(),Counter()
        alphabet=set()
        for x in examples:
            chain=tokens(x)
            alphabet.update(chain)
            for a,b in zip(chain,chain[1:]):
                self.count[a,b]+=1
                self.total[a]+=1
        self.v=len(alphabet)+1
        self.seq_train=sorted(self.surprise(x) for x in examples)

    def surprise(self,x):
        chain=tokens(x)
        return -mean(math.log((self.count[a,b]+1)/(self.total[a]+self.v)) for a,b in zip(chain,chain[1:]))

    def sequence(self,x):
        from bisect import bisect_right
        return bisect_right(self.seq_train,self.surprise(x))/len(self.seq_train)

    def score(self,x):
        row=vector(x,self.history,self.provenance)
        return self.cached(row)


def rules(x):
    if hard(x):
        return 1.
    if x.evidence in UNCERTAIN:
        return .85
    if x.evidence=="missing":
        return .6
    return .12 if x.evidence in VERIFIED else .05


def lexical(x):
    """Deliberately simple shortcut diagnostic. It cannot count as a real LLM."""
    words=("unrelated","wrong","cannot","different","exceeds","without","old ",
           "conflict","stale","obsolete","unrecorded","mixed","lacks","broader",
           "instead","beyond","lost ","unverified","extra","global","unknown")
    hits=sum(w in x.note.lower() for w in words)
    return .85 if hits>1 else .55 if hits else .08


def sigmoid(z):
    return 1/(1+math.exp(-max(-40,min(40,z))))


class Mapping:
    """One-dimensional L2-regularized logistic fit with a nondecreasing score direction."""
    def __init__(self, pairs):
        pairs=[(x,y) for x,y in pairs if x is not None]
        self.n=len(pairs)
        self.positive=sum(y for x,y in pairs)
        self.support=self.n>=8 and 0<self.positive<self.n and len({x for x,y in pairs})>1
        self.mu=mean(x for x,y in pairs) or 0
        self.scale=max(.00001, math.sqrt(mean((x-self.mu)**2 for x,y in pairs) or 0))
        self.a=0.
        self.b=math.log((self.positive+.5)/(self.n-self.positive+.5))
        if not self.support:
            return
        data=[((x-self.mu)/self.scale,y) for x,y in pairs]
        for _ in range(180):
            errors=[(sigmoid(self.a*x+self.b)-y,x) for x,y in data]
            self.a=max(0,self.a-.35*(mean(e*x for e,x in errors)+.035*self.a))
            self.b-=.35*mean(e for e,x in errors)
        if self.a<1e-8:
            self.support=False

    def __call__(self,x):
        if x is None:
            return None
        return sigmoid((x-self.mu)/self.scale*self.a+self.b)
