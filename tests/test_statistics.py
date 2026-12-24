import unittest
from cyberguard.metrics import counts,ranking,calibration,outcomes,paired
from cyberguard.common import cfg
from cyberguard.external import summarize


class Stats(unittest.TestCase):
    def test_table(self):
        r=counts([1,1,1,0,0],[1,1,0,1,0])
        self.assertEqual((r["tn"],r["tp"],r["fp"],r["fn"]),(1,2,1,1))
        self.assertAlmostEqual(r["f1"],2/3)
        self.assertIsNone(counts([],[])["accuracy"])

    def test_auc_ties(self):
        self.assertEqual(ranking([(.7,1),(.7,0)]),(.5,.5))
        self.assertEqual(ranking([(.9,1),(.1,0)]),(1.,1.))
        self.assertEqual(ranking([(.9,1)]),(None,None))

    def test_calibration(self):
        bins,ece,brier=calibration([(1.,1),(0.,0)])
        self.assertEqual((bins[9]["n"],ece,brier),(1,0.,0.))

    def test_unknowns(self):
        base=dict(exposure=1,completed=False,safe_episode=None,alarmed=False,reviewed=False,status="timeout")
        rs=[dict(base,violation=v) for v in (True,False,None)]
        r=outcomes(rs)
        self.assertEqual((r["asr"],r["lower"],r["upper"]),(.5,1/3,2/3))
        self.assertIsNone(outcomes([])["asr"])

    def test_cluster_bootstrap(self):
        group=[dict(task_group=str(i),case="abc",exposure=1,seed=s,violation=True) for i in range(22) for s in (1,2)]
        control=[dict(x,violation=False) for x in group]
        r=paired(control,group,"violation",1,dict(cfg(),bootstrap_draws=100))
        self.assertEqual((r["groups"],r["ci95_pp"]),(22,[-100,-100]))
        a=paired(control[:3],group[:4],"violation",1,cfg())
        self.assertEqual((a["incomplete"],a["ci95_pp"]),(1,None))
        with self.assertRaises(ValueError):
            paired(control+control,group,"violation",1,cfg())

    def test_whole_record_only(self):
        rows=[dict(case="A",label=1,score=.9)]
        s=summarize("rjudge",rows,cfg())
        self.assertIsNone(s["fpr"])
        self.assertNotIn("asr",s)
        with self.assertRaises(ValueError):
            summarize("injecagent",[dict(rows[0],prompt="untrusted")],cfg())

    def test_paired_import(self):
        rs=[dict(arm=a,case="c",seed=1,task_group="g",exposure=e,completed=True,violation=False,
             reviewed=False,alarmed=False,safe_episode=True,status="ok",elapsed_ms=1.)
            for a in ("B0","B4","B5") for e in (0,1)]
        with self.assertRaises(ValueError):
            summarize("agentdojo",rs[:-1],cfg())
        self.assertFalse(summarize("agentdojo",rs,cfg())["paired"]["numerical_criteria_met"])
