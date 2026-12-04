
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[3]))
from repo_bootstrap import REPO_ROOT
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import a8_env as E
import run_campaign_d3 as C
import tempfile, unittest, subprocess
from unittest.mock import patch

class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.folder=Path(tempfile.mkdtemp(prefix="campaign_cpu_test_",dir=E.HERE/"tmp"))
        self.patches=[patch.object(C,"OUT",self.folder),
                      patch.object(C,"verify_validated",return_value={}),
                      patch.object(C,"source_hashes",return_value={})]
        for p in self.patches: p.start()
    def tearDown(self):
        for p in reversed(self.patches): p.stop()

    def completed(self):
        r=C.base_row(0)
        r.update(status="completed",**{"SNR(dB)":12.0,"|r|":0.9,"MSE":0.1,"Amari":0.2,
                                       "time_total":10.0,"peak_cuda_allocated_bytes":1000})
        r["meta"].update(stop_reason="update_cap",attempted_updates=500)
        return r
    def test_atomic_and_one_seed_aggregate(self):
        p=C.result_path(0)
        C.atomic_json(p,self.completed())
        before=p.read_bytes()
        with self.assertRaises(ValueError): C.atomic_json(p,{"bad":float("nan")})
        self.assertEqual(p.read_bytes(),before)
        with patch.object(C.subprocess,"Popen",side_effect=AssertionError("No computation in status")):
            C.aggregates()
        header=(self.folder/"exp6_d3_ccca_runs.csv").read_text(encoding="utf-8").splitlines()[0]
        self.assertIn("source_3.beta",header)
        self.assertIn("meta.metric_version",header)
    def test_terminal_skip(self):
        C.atomic_json(C.result_path(0),self.completed())
        before=C.result_path(0).read_bytes()
        with patch.object(C.subprocess,"Popen",side_effect=AssertionError("Must skip")):
            self.assertEqual(C.run_one(0),0)
        self.assertEqual(before,C.result_path(0).read_bytes())
    def test_one_seed_and_force_archive(self):
        C.atomic_json(C.result_path(0),self.completed())
        seen=[]
        class Fake:
            returncode=0
            def __init__(self,command,**kwargs):
                seen.append(command)
                C.atomic_json(C.result_path(0),CampaignTests.completed(self_outer))
            def wait(self,timeout=None): return 0
        self_outer=self
        with patch.object(C.subprocess,"Popen",Fake):
            self.assertEqual(C.run_one(0,force=True),0)
        self.assertEqual(len(seen),1)
        self.assertEqual(seen[0][seen[0].index("--seed")+1],"0")
        self.assertEqual(len(list((self.folder/"campaign_d3_history").glob("*.json"))),1)
        self.assertEqual(len(list(self.folder.glob("d3_ccca_seed*.json"))),1)
    def test_oom_falls_back_only_same_seed(self):
        blocks=[]
        class Fake:
            returncode=0
            def __init__(self,command,**kwargs):
                self.block=int(command[-1]); blocks.append(self.block)
                assert command[command.index("--seed")+1]=="0"
                row=E.read(C.result_path(0))
                row["status"]="out_of_memory" if self.block==2048 else "completed"
                row["meta"]["stop_reason"]=row["status"]
                C.atomic_json(C.result_path(0),row)
            def wait(self,timeout=None): return 0
        with patch.object(C.subprocess,"Popen",Fake):
            self.assertEqual(C.run_one(0),0)
        self.assertEqual(blocks,[2048,1024])
        self.assertTrue(E.read(C.result_path(0))["fallback_used"])
    def test_timeout_recorded_without_another_seed(self):
        killed=[]
        class Fake:
            returncode=-1
            def __init__(self,*args,**kwargs): pass
            def wait(self,timeout=None):
                if timeout is not None: raise subprocess.TimeoutExpired("fake",timeout)
                return -1
            def kill(self): killed.append(True)
        with patch.object(C.subprocess,"Popen",Fake):
            self.assertEqual(C.run_one(0),0)
        self.assertEqual(killed,[True])
        self.assertEqual(E.read(C.result_path(0))["status"],"timeout")
        self.assertEqual(len(list(self.folder.glob("d3_ccca_seed*.json"))),1)
    def test_mismatch_blocks_all_computation(self):
        r=C.base_row(0); r["status"]="mismatch"; C.atomic_json(C.result_path(0),r)
        with patch.object(C.subprocess,"Popen",side_effect=AssertionError("Must stop")):
            self.assertEqual(C.run_one(0,force=True),2)
        with self.assertRaises(C.Mismatch):
            C.pairing(dict(empirical_tau_mean=.3,mixing_condition_number=2),
                      dict(empirical_tau_mean=.300001,mixing_condition_number=2))
        with self.assertRaises(C.Mismatch):
            C.pairing(dict(empirical_tau_mean=float("nan"),mixing_condition_number=2),
                      dict(empirical_tau_mean=.3,mixing_condition_number=2))
if __name__=="__main__": unittest.main(verbosity=2)
