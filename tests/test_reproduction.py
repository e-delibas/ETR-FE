import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


class PackageTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(run.plan(["diagnostics"]),["ablation","event_baselines","horizon_sensitivity","diagnostics"])
        self.assertEqual(run.plan(["forward_holdout"]),["forward_holdout"])
        self.assertEqual(len(run.plan(["all"])),16)
        self.assertEqual(set(run.REPORTS),{p.name for p in (ROOT/"results/expected").glob("*.json")})
        names=[n for e in run.plan(["all"]) for n in run.output_names(e)]
        self.assertEqual(sorted(names),sorted(run.REPORTS))
        self.assertEqual(len(names),len(set(names)))

    def test_working_directory_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            temp=Path(temp)
            data=temp/"data"
            data.mkdir()
            fake={}
            for name,(url,_) in run.ARCHIVES.items():
                (data/name).write_bytes(name.encode())
                fake[name]=(url,sha(data/name))
            with patch.object(run,"ARCHIVES",fake):
                work=run.prepare(data,temp/"run")
                self.assertTrue((work/"reports/01_divvy_pilot.json").is_file())
                self.assertFalse((work/"reports/05_divvy_temporal_test.json").exists())
                self.assertFalse((work/"extensions/07_ablation.json").exists())
                self.assertFalse((work/"19_Chicago.json").exists())
                self.assertFalse((work/"events07").exists())
                self.assertEqual(sha(work/"frozen_models/Chicago/B3.cbm"),sha(ROOT/"models/Chicago/B3.cbm"))
                self.assertEqual(run.prepare(data,temp/"run"),work)
                (work/"feature_engineering.py").write_text("modified")
                with self.assertRaises(ValueError):
                    run.prepare(data,temp/"run")

    def test_sources(self):
        for f in [*ROOT.glob("*.py"),*(ROOT/"src").glob("*.py"),*(ROOT/"experiments").glob("*.py")]:
            compile(f.read_text(),str(f),"exec")
        self.assertEqual(sha(ROOT/"src/hybrid.py"),"9f3b07785daef8afd89d9b1aa923775430b819ebdba9abbf2abd19dd3114982e")
        for f in (ROOT/"reference").glob("*.json"):
            json.loads(f.read_text())
        run.verify()

    def test_locked_models_and_october_bootstrap(self):
        for city in run.CITIES:
            folder=ROOT/"models"/city
            prior=json.loads((folder/"result.json").read_text())
            future=json.loads((ROOT/"results/expected"/f"forward_holdout_{city}.json").read_text())
            self.assertEqual(sha(ROOT/"reference/LOCK.md"),future["lock_sha256"])
            for name in ("A","B3"):
                model=name+".cbm"
                self.assertEqual(sha(folder/model),prior["artifacts"][model])
                self.assertEqual(sha(folder/model),future["models"][name]["sha256"])
            rows=future["daily"]
            counts=np.array([row["n"] for row in rows])
            self.assertEqual(len(rows),31)
            self.assertEqual(int(counts.sum()),future["n"])
            for name in ("A","B3"):
                self.assertAlmostEqual(np.average([row[name] for row in rows],weights=counts),future["metrics"][name]["brier"],places=10)
            diff=np.array([row["B3"]-row["A"] for row in rows])*counts
            draws=np.random.default_rng(42).integers(31,size=(5000,31))
            interval=np.quantile(diff[draws].sum(1)/counts[draws].sum(1),[.025,.975])
            np.testing.assert_allclose(interval,future["comparisons"]["B3_minus_A"]["ci95"],atol=1e-10,rtol=0)


class KernelTests(unittest.TestCase):
    def call(self,source,symbol,width,arrays,cut,until,H):
        s,e,o,d,u,t,target=[np.ascontiguousarray(a,dtype=np.int32) for a in arrays]
        with tempfile.TemporaryDirectory() as folder:
            lib=Path(folder)/"kernel.so"
            subprocess.run(["g++","-std=c++17","-O2","-fopenmp","-shared","-fPIC",str(ROOT/"src"/source),"-o",str(lib)],check=True)
            fun=getattr(ct.CDLL(str(lib)),symbol)
            fun.restype=None
            fun.argtypes=[ct.c_int]*7+[np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")]*7+[np.ctypeslib.ndpointer(np.float64,2,flags="C_CONTIGUOUS")]
            out=np.zeros((len(t),width))
            fun(len(s),len(t),2,cut,cut,until,H,s,e,o,d,u,t,target,out)
        return out

    def test_exact_age_against_bruteforce(self):
        s=np.array([0,10,20,30,40,50,7990,8000,8009,8010,8020])
        e=s+np.array([20,31,55,24,50,15,50,10,20,40,30])
        o=np.array([0,0,1,0,1,0,0,1,0,1,0])
        d=np.array([1,1,0,1,1,0,1,0,1,1,1])
        u=np.array([0,1,0,0,1,1,0,1,1,0,0])
        t=np.array([8000,8010,8020,8050])
        target=np.array([1,1,0,1]);cut=8000;H=30
        out=self.call("seconds.cpp","exact",6,(s,e,o,d,u,t,target),cut,9000,H)
        truth=[]
        for now,D in zip(t,target):
            ps=[]
            for j in np.flatnonzero((s<=now)&(e>now)&(s>now-7200)):
                a=now-s[j];risk=(s+a+H<cut)&(e>s+a);hit=risk&(d==D)&(e<=s+a+H)
                same=u==u[j];loc=o==o[j]
                def counts(mask):
                    return np.array([(mask&same&loc).sum(),(mask&~same&loc).sum(),(mask&same).sum(),mask.sum()],float)
                n,m,q,b=counts(risk);h,g,r,c=counts(hit)
                ps.append([(h+20*r/max(1,q))/(n+20),(h+20*(g+20*c/max(1,b))/(m+20))/(n+20)])
            if ps:
                p=np.asarray(ps)
                truth.append(np.stack([p.sum(0),p.max(0),1-(1-p).prod(0)],axis=1).ravel())
            else:
                truth.append(np.zeros(6))
        np.testing.assert_allclose(out,truth,atol=1e-12,rtol=0)

    def test_mobility_against_bruteforce(self):
        s=np.array([0,10,20,30,40,50,7990,8000,8009,8010,8020])
        e=s+np.array([20,31,55,24,50,15,50,10,20,40,30])
        o=np.array([0,0,1,0,1,0,0,1,0,1,0])
        d=np.array([1,1,0,1,1,0,1,0,1,1,1])
        u=np.array([0,1,0,0,1,1,0,1,1,0,0])
        t=np.array([8000,8010,8020,8050]);target=np.array([1,1,0,1])
        cut=8000;H=30
        out=self.call("mobility.cpp","mobility",3,(s,e,o,d,u,t,target),cut,9000,H)
        strata=6*((s//86400+3)%7>=5)+s%86400//14400
        truth=[]
        for now,D in zip(t,target):
            ps=[]
            for j in np.flatnonzero((s<=now)&(e>now)&(s>now-7200)):
                a=now-s[j];risk=(s+7200+H<cut)&(e>s+a)
                hit=risk&(d==D)&(e<cut)&(e<=s+a+H)
                mask=u==u[j]
                p=0.0
                for k,m in enumerate((mask,mask&(o==o[j]),mask&(o==o[j])&(strata==strata[j]))):
                    n=(risk&m).sum();h=(hit&m).sum()
                    p=h/max(1,n) if k==0 else (h+20*p)/(n+20)
                ps.append(p)
            truth.append([sum(ps),max(ps,default=0),1-np.prod(1-np.array(ps))])
        np.testing.assert_allclose(out,truth,atol=1e-12,rtol=0)


if __name__=="__main__":
    unittest.main()
