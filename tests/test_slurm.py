from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock
from tempfile import TemporaryDirectory
from pathlib import Path
from cyberguard import scheduler as sl
from cyberguard.rtx import reference,knn
from cyberguard.contracts import starter
from cyberguard.local import hardware,check_allocation
from cyberguard.common import load

ENV=dict(SLURM_JOB_PARTITION="RTX",SLURM_JOB_ID="123",CUDA_VISIBLE_DEVICES="4")


def response(text):
    return SimpleNamespace(returncode=0,stdout=text,stderr="")


class Guards(unittest.TestCase):
    def test_valid_plan(self):
        plan=sl.plan()
        self.assertEqual(len(plan),5)
        for obj in plan:
            self.assertIn("--partition=RTX",obj["command"])
            self.assertEqual(obj["gpu"],"--gres=gpu:2080_ti:1" in obj["command"])
            self.assertLessEqual(obj["minutes"],120)

    def test_tamper(self):
        template=sl.template("probe").read_text()
        for bad in (template.replace("RTX","other"),template.replace("2080_ti:1","2080_ti:2"),
                    template+"\n#SBATCH --partition=other",template+"\nexport CUDA_VISIBLE_DEVICES=0"):
            with self.assertRaises(ValueError):
                sl.validate("probe",bad)

    def test_missing_and_wrong(self):
        check_allocation(ENV)
        for env in ({},dict(ENV,SLURM_JOB_PARTITION="rtx"),dict(ENV,SLURM_JOB_ID=""),
                    dict(ENV,CUDA_VISIBLE_DEVICES="0,1"),dict(ENV,CUDA_VISIBLE_DEVICES="")):
            with self.assertRaises(ValueError):
                check_allocation(env)

    def test_wrong_device(self):
        for count,device,available,cap in [(2,"RTX 2080 Ti",True,(7,5)),(1,"unexpected",True,(7,5)),
                                          (1,"RTX 2080 Ti",False,(7,5)),(1,"RTX 2080 Ti",True,(8,0))]:
            torch=Mock()
            cuda=torch.cuda
            cuda.is_available.return_value=available
            cuda.device_count.return_value=count
            cuda.get_device_name.return_value=device
            cuda.get_device_capability.return_value=cap
            with self.assertRaises(ValueError):
                hardware(torch,ENV)
            torch.ones.assert_not_called()

    def test_budget_and_duplicate(self):
        s=sl.state_initial()
        s["gpu_minutes"]=470
        sl.reserve(s,"probe")
        with self.assertRaises(ValueError):
            sl.reserve(s,"cpu")
        s["active"]=None
        with self.assertRaises(ValueError):
            sl.reserve(s,"eval")

    def test_reconcile(self):
        s=sl.state_initial()
        job=sl.reserve(s,"probe")
        job["id"]="333"
        with patch.object(sl,"save"),patch.object(sl,"run_command",return_value=response("333|PENDING")):
            self.assertFalse(sl.reconcile(s))
            self.assertEqual(s["active"],0)
        with patch.object(sl,"save"),patch.object(sl.shutil,"which",return_value="sacct"),patch.object(sl,"run_command",
                side_effect=[response(""),response("333|COMPLETED|0:0")]),patch.object(sl,"validate_receipt",return_value={}):
            self.assertTrue(sl.reconcile(s))
        self.assertIsNone(s["active"])
        self.assertIn("probe",s["completed"])

    def test_failed_or_missing_receipt(self):
        for status in ("FAILED|1:0","COMPLETED|0:0"):
            s=sl.state_initial()
            job=sl.reserve(s,"pilot")
            job["id"]="444"
            with patch.object(sl,"save"),patch.object(sl.shutil,"which",return_value="sacct"),patch.object(sl,"run_command",
                    side_effect=[response(""),response("444|"+status)]),patch.object(sl,"validate_receipt",side_effect=FileNotFoundError):
                with self.assertRaises(RuntimeError):
                    sl.reconcile(s)
            self.assertEqual(s["failed"],"pilot")
            self.assertNotIn("pilot",s["completed"])

    def test_reference_knn(self):
        self.assertEqual(reference([(1,2),(4,5)],[(1,2),(1,3)]),[0,1,18,13])
        with TemporaryDirectory() as tmp:
            out=knn(*starter(),Path(tmp),backend=lambda a,b:(reference(a,b),{"backend":"test"}))
            self.assertEqual(out["shadow"]["n"],192)
            self.assertEqual(load(Path(tmp)/"knn_frozen.json")["train"],180)

    def test_end_to_end_submission_with_fake_queue(self):
        import sys
        import types
        queued=[]
        def fake(args):
            if args[0]=="squeue":
                return response("")
            if args[0]=="sbatch":
                if "--test-only" in args:
                    return response("")
                queued.append(args)
                return response(str(len(queued)))
            if args[0]=="sacct":
                return response(str(len(queued))+"|COMPLETED|0:0")
            raise AssertionError(args)
        fake_lock=types.SimpleNamespace(flock=lambda *a:None,LOCK_EX=1,LOCK_NB=2)
        with TemporaryDirectory() as tmp, patch.object(sl,"preflight",return_value=True), \
                patch.object(sl,"TRACK",Path(tmp)),patch.object(sl,"STATE",Path(tmp)/"s.json"), \
                patch.object(sl.shutil,"which",return_value="sacct"),patch.object(sl,"run_command",side_effect=fake), \
                patch.dict(sys.modules,{"fcntl":fake_lock}),patch.object(sl,"validate_receipt",return_value={
                "result":{"model_gate":"READY","model_reason":"mock"}}),patch("builtins.print"):
            one=sl.odin(once=True)
            self.assertEqual(one["active"],0)
            end=sl.odin()
            self.assertEqual(len(end["completed"]),5)
            self.assertEqual(end["gpu_minutes"],165)
            self.assertEqual(sl.odin()["gpu_minutes"],165)
            self.assertEqual(len(queued),5)
