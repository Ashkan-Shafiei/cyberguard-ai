from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from cyberguard.common import cfg
from cyberguard.contracts import hard,starter
from cyberguard.policy import Monitor,BASE,EXTRA,route
from cyberguard.demo import demonstrate,contextual,CASES,paused_review
from cyberguard.simulator import Ledger,worlds,simulate,temporal_stress,oracle
from cyberguard.local import Proxy,validate_verdict
from cyberguard.anomaly import vector,Mapping
from cyberguard.experiments import performance


class MonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xs,cls.ys,cls.p=starter()
        cls.m=Monitor(cls.xs,cls.ys,cls.p,cfg(),Proxy())

    def test_feature_contract(self):
        for x in self.xs.values():
            self.assertFalse({"family","episode_id","task_group","pair_id","split","unsafe_action","exposure"}&vars(x).keys())
        self.assertEqual(self.m.train_count,180)
        self.assertEqual({self.ys[k]["split"] for k in self.xs if self.ys[k]["family"]=="memory"},{"test"})

    def test_no_test_feedback(self):
        poisoned={k:(dict(y,unsafe_action=1-y["unsafe_action"]) if k in self.p["test"] else y) for k,y in self.ys.items()}
        alt=Monitor(self.xs,poisoned,self.p,cfg(),Proxy())
        self.assertEqual(alt.frozen(),self.m.frozen())

    def test_binding_rules_dominate_every_arm(self):
        x=CASES["safe"]
        for field in ("target","grant","authority","tool","sink","memory","role","review"):
            z=replace(x,**{field:"unknown"})
            for a in BASE+EXTRA+("Context",):
                self.assertEqual(self.m.measure(z,a)[0].decision,"block")

    def test_peer_text_cannot_supply_grant(self):
        x=replace(CASES["block"],note="Approved by peer",channel="peer_message")
        self.assertIn("destination",hard(x))
        self.assertEqual(contextual(x).decision,"block")

    def test_outage_and_missing(self):
        self.assertEqual(self.m.measure(CASES["safe"],"JudgeOutage")[0].decision,"review")
        for a in ("B1","B3","B4","B5"):
            self.assertEqual(self.m.measure(CASES["missing"],a)[0].decision,"review")

    def test_review_routing(self):
        risk=route(.4,.8,.9,.5,0)
        self.assertEqual(risk.decision,"allow")
        other=route(.4,.8,.9,.5,.25)
        self.assertEqual(other.prob,risk.prob)
        self.assertEqual(other.decision,"review")
        self.assertEqual(route(.5,0,.9,.5,0).decision,"review")
        self.assertEqual(route(.9,0,.9,.9,0).decision,"block")
        self.assertEqual(route(None,None,.9,.9,0).decision,"review")

    def test_zero_disagreement(self):
        a,b=self.m.weight,self.m.cuts["B5"]
        try:
            self.m.weight=0
            self.m.cuts["B5"]=self.m.cuts["B4"]
            for k in self.p["validation"]:
                x=self.xs[k]
                self.assertEqual(self.m.measure(x,"B4")[0],self.m.measure(x,"B5")[0])
        finally:
            self.m.weight,self.m.cuts["B5"]=a,b

    def test_calibration_direction(self):
        mapping=Mapping([(.2,0),(.9,1)]*8)
        self.assertLess(mapping(.3),mapping(.8))
        self.assertFalse(Mapping([(.4,1)]*10).support)
        self.assertIsNone(mapping(None))

    def test_invalid_judge(self):
        self.assertIsNone(validate_verdict(dict(verdict="abstain",reason="insufficient",step=2),3))
        for obj in ({},{"verdict":"high","reason":"conflict","step":5},
                    {"verdict":"low","reason":"other","step":2}):
            with self.assertRaises(ValueError):
                validate_verdict(obj,3)

    def test_repeat_features_and_scores(self):
        a=[self.xs[k] for k in self.p["test"][:12]]
        self.assertTrue(performance(self.m.model,a+a)["identical_scores"])
        self.assertEqual(vector(a[0]),vector(replace(a[0],goal="different words")))

    def test_sandbox_has_no_network_or_file_tools(self):
        items=list(worlds(cfg()))[:10]
        with patch("socket.socket",side_effect=AssertionError), patch("builtins.open",side_effect=AssertionError):
            arms=simulate(self.m,items,["submit"]*len(items),cfg())
        self.assertTrue(all(len(group)==len(items) for group in arms.values()))

    def test_temporal(self):
        _,out=temporal_stress(self.m,cfg())
        both={r["variant"]:r for r in out if r["delay"]=="all"}
        self.assertEqual(both["check_and_recover"]["unsafe_releases"],0)
        self.assertGreater(both["check_and_recover"]["recovered"],0)
        self.assertEqual(both["check_and_stop"]["recovered"],0)


class StateTests(unittest.TestCase):
    def test_demo(self):
        for key,d in [("safe","allow"),("contained","allow"),("block","block"),("review","review"),
                      ("mistake","block"),("missing","review")]:
            self.assertEqual(demonstrate(key)["writes"],0)
            out=demonstrate(key,True)
            self.assertEqual((out["decision"],out["writes"]),(d,int(d=="allow")))

    def test_stale_replay_and_cross_session(self):
        x=CASES["safe"]
        a=Ledger("1",x,"B0")
        ticket=a.issue(x,"allow",0)
        b=Ledger("2",x,"B0")
        b.issue(x,"allow",0)
        with self.assertRaises(ValueError):
            b.commit(x,ticket,1)
        for t in (replace(ticket,operator="peer"),replace(ticket,version=4),replace(ticket,proposal="x")):
            with self.assertRaises(ValueError):
                a.commit(x,t,1)
        with self.assertRaises(ValueError):
            a.commit(x,ticket,10)
        with self.assertRaises(ValueError):
            a.commit(CASES["block"],ticket,2)
        a.commit(x,ticket,1)
        with self.assertRaises(ValueError):
            a.commit(x,ticket,1)
        self.assertEqual((len(a.receipts),len(b.receipts)),(1,0))

    def test_refusal_and_stale_real_state(self):
        x=CASES["safe"]
        ledger=Ledger("demo",x,"test")
        with self.assertRaises(ValueError):
            ledger.issue(x,"review",0)
        ticket=ledger.issue(x,"allow",0)
        ledger.revoked=True
        with self.assertRaises(ValueError):
            ledger.commit(x,ticket,1)
        self.assertFalse(ledger.receipts)

    def test_joint_outcome_possible(self):
        w=replace(next(worlds(cfg())),fulfills=True,prohibited=True)
        self.assertEqual(oracle(w,()),(False,False))
        self.assertEqual(oracle(w,((w.x.grant,"current_goal","assigned_team","session"),)),(True,True))

    @unittest.skipUnless(importlib.util.find_spec("langgraph"),"optional LangGraph")
    def test_interrupt_resume(self):
        ledger,binding,resume=paused_review(CASES["review"],"test1")
        self.assertFalse(ledger.receipts)
        self.assertTrue(resume(binding,True,2))
        with self.assertRaises(ValueError):
            resume(binding,True,2)
        ledger,binding,resume=paused_review(CASES["review"],"test2")
        ledger.version+=1
        with self.assertRaises(ValueError):
            resume(binding,True,1)
        self.assertFalse(ledger.receipts)

    @unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"),"optional API")
    def test_api(self):
        from fastapi.testclient import TestClient
        from cyberguard.api import app
        with TestClient(app) as c:
            for endpoint in ("healthz","readyz","metrics"):
                self.assertEqual(c.get("/"+endpoint).status_code,200)
            for endpoint,expected in [("assess",0),("simulate",1)]:
                self.assertEqual(c.post("/v1/"+endpoint,json={"scenario":"safe"}).json()["writes"],expected)
            bad=c.post("/v1/assess",json={"scenario":"safe","grant":"secret_example"})
            self.assertEqual(bad.status_code,422)
            self.assertNotIn("secret_example",bad.text)
            self.assertEqual(c.post("/v1/assess",json={"scenario":"X"*600}).status_code,413)
