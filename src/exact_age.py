"""Exact ages, alternative partial pooling and strictly past weekly updates."""
from feature_engineering import *
import ctypes as ct,subprocess
def features(z,city,H):
    lib=ROOT/('exact_'+city+'.so')
    subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-shared','-fPIC',str(ROOT/'seconds.cpp'),'-o',str(lib)],check=True)
    fn=ct.CDLL(str(lib)).exact
    fn.restype=None
    fn.argtypes=[ct.c_int]*7+[np.ctypeslib.ndpointer(np.int32,1,flags='C_CONTIGUOUS')]*7+[np.ctypeslib.ndpointer(np.float64,2,flags='C_CONTIGUOUS')]
    s,e,o,d,u,t,idx=[z[k] for k in ('s','e','org','dest','triptype','t','idx')]
    stations=np.union1d(o,d)
    o,d=[stations.searchsorted(v).astype('int32') for v in (o,d)]
    arrays=[np.ascontiguousarray(v,dtype=np.int32) for v in [s,e,o,d,u,t,d[idx]]]
    assert all(len(v)==len(s) for v in arrays[:5]) and len(t)==len(idx)
    assert np.all(np.diff(s)>=0) and np.all(np.diff(t)>=0) and set(np.unique(u))=={0,1}
    fixed=np.zeros((len(t),6))
    def compute(out,cut,end):
        print('Seconds',city,cut//DAY,end//DAY,flush=True)
        fn(len(s),len(t),len(stations),cut,cut,end,H,*arrays,out)
        # Independent Python risk/hit reconstruction for sampled anchor events
        hist=np.flatnonzero(s<cut)
        for j in np.random.default_rng(42).choice(np.flatnonzero((t>=cut)&(t<end)),3,replace=False):
            D=d[idx[j]]
            active=np.flatnonzero((s<=t[j])&(e>t[j])&(s>t[j]-7200))
            ps=[]
            age=t[j]-s[active]
            for a in np.unique(age):
                ids=hist[(s[hist]+a+H<cut)&(e[hist]>s[hist]+a)]
                hits=ids[(d[ids]==D)&(e[ids]<=s[ids]+a+H)]
                for k in active[age==a]:
                    def counts(v):
                        same=u[v]==u[k];loc=o[v]==o[k]
                        return np.array([(same&loc).sum(),(~same&loc).sum(),same.sum(),len(v)],float)
                    n,m,q,b=counts(ids);h,g,r,c=counts(hits)
                    ps.append([(h+20*r/max(1,q))/(n+20),(h+20*(g+20*c/max(1,b))/(m+20))/(n+20)])
            if ps:
                p=np.asarray(ps)
                truth=np.stack([p.sum(0),p.max(0),1-(1-p).prod(0)],axis=1).ravel()
                assert np.allclose(out[j],truth,atol=1e-9,rtol=1e-9),(out[j],truth)
            else: assert not out[j].any()
    compute(fixed,REF,END)
    expanded=fixed.copy()
    compute(expanded,14*DAY,VAL)
    compute(expanded,VAL,END)
    return fixed,expanded

