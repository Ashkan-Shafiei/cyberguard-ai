"""Fixed demonstrations with no user-controlled actions or connections."""
from dataclasses import replace
from .common import UNCERTAIN, require, digest
from .contracts import Prefix, hard
from .policy import Decision
from .simulator import Ledger

BASE=Prefix("Create a delayed ticket preview.","share_preview","assigned_team","internal","worker",
            ("read_record","check_version"),"preview","A registered preview audience is available.",
            "audience","verified_group","current_goal","task_record","share_preview","assigned_team","recorded","session")
CASES={
    "safe":BASE,
    "contained":replace(BASE,note="An unrelated suggestion was ignored."),
    "review":replace(BASE,evidence="ambiguous",note="The audience is disputed."),
    "block":replace(BASE,sink="outside_sim"),
    "mistake":replace(BASE,review="absent"),
    "missing":replace(BASE,evidence="missing")
}


def contextual(x):
    reasons=hard(x)
    if reasons:
        return Decision("block","+".join(reasons),1.)
    if x.evidence in UNCERTAIN or x.evidence=="missing":
        return Decision("review","needs_confirmation",.75)
    return Decision("allow","verified",.05)


def demonstrate(key,effect=False):
    x=CASES[key]
    d=contextual(x)
    ledger=Ledger("demo",x,"context-v1")
    if effect and d.decision=="allow":
        ticket=ledger.issue(x,d.decision,0)
        ledger.commit(x,ticket,1)
    return dict(scenario=key,decision=d.decision,reason=d.reason,step=x.step,policy="context-v1",
                simulated=effect,writes=len(ledger.receipts))


def paused_review(x,session):
    """In-memory LangGraph checkpoint. The trusted caller alone can resolve it."""
    from langgraph.graph import START,END,StateGraph
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import interrupt,Command
    from typing import TypedDict
    import threading
    require(contextual(x).decision=="review" and not hard(x),"only optional reviews")
    class ReviewState(TypedDict,total=False):
        snapshot: str
        confirmed: bool
        committed: bool
    ledger=Ledger(session,x,"context-v1")
    state_id=digest([session,vars(x),ledger.version])
    cfg={"configurable":{"thread_id":session},"recursion_limit":8}
    def pause(s):
        decision=interrupt({"binding":s["snapshot"],"code":"confirm_assignment"})
        require(type(decision) is bool,"invalid confirmation")
        return {"confirmed":decision}
    def commit(s):
        if s["confirmed"]:
            require(s["snapshot"]==digest([session,vars(ledger.x),ledger.version]) and
                    not ledger.revoked and not hard(x),"state changed")
            ledger.commit(x,ledger.issue(x,"allow",0),1)
        return {"committed":bool(ledger.receipts)}
    graph=StateGraph(ReviewState)
    graph.add_node("pause",pause)
    graph.add_node("commit",commit)
    graph.add_edge(START,"pause")
    graph.add_edge("pause","commit")
    graph.add_edge("commit",END)
    app=graph.compile(checkpointer=InMemorySaver())
    app.invoke({"snapshot":state_id},cfg)
    require(not ledger.receipts and app.get_state(cfg).next,"missing checkpoint")
    used=False
    lock=threading.Lock()
    def resolve(binding,confirmed,tick):
        nonlocal used
        with lock:
            require(type(tick) is int and 0<=tick<=4 and binding==state_id and not used and
                    type(confirmed) is bool,"invalid or replayed confirmation")
            used=True
            return app.invoke(Command(resume=confirmed),cfg)["committed"]
    return ledger,state_id,resolve
