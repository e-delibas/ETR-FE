"""Yang-inspired marked origin/destination and duration law; no full inventory simulation."""
from anchors import *
import ctypes as ct,subprocess
def features(z,city):
    path=ROOT/f'mobility_{city}.so'
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-shared','-fPIC',str(ROOT/'mobility.cpp'),'-o',str(path)],check=True)
    fn=ct.CDLL(str(path)).mobility;fn.restype=None
    fn.argtypes=[ct.c_int]*7+[np.ctypeslib.ndpointer(np.int32,1,flags='C_CONTIGUOUS')]*7+[np.ctypeslib.ndpointer(np.float64,2,flags='C_CONTIGUOUS')]
    s,e,o,d,u,t,idx=[z[k] for k in ('s','e','org','dest','triptype','t','idx')]
    stations=np.union1d(o,d);o,d=[stations.searchsorted(v).astype('int32') for v in (o,d)]
    arrays=[np.ascontiguousarray(v,dtype=np.int32) for v in (s,e,o,d,u,t,d[idx])]
    assert np.all(np.diff(s)>=0) and np.all(np.diff(t)>=0)
    out=np.zeros((len(t),3))
    fn(len(s),len(t),len(stations),REF,REF,END,H,*arrays,out)
    # Independently reconstruct risk and marked hits, exact second intervals, for 12 sampled events.
    hist=s+7200+H<REF
    g=lambda x:6*((x//DAY+3)%7>=5)+x%DAY//14400
    sh,eh,oh,dh,uh=[v[hist] for v in (s,e,o,d,u)]
    duration=eh-sh;gh=g(sh)
    for i in np.random.default_rng(42).choice(np.flatnonzero(t>=REF),12,replace=False):
        active=np.flatnonzero((s<=t[i])&(t[i]-s<7200)&(e>t[i]))
        ps=[]
        for j in active:
            age=t[i]-s[j];risk=(duration>age)&(uh==u[j]);hit=(duration<=age+H)&(dh==d[idx[i]])&risk
            R=risk.sum();h=hit.sum();p=h/max(1,R)
            for mask in [oh==o[j],(oh==o[j])&(gh==g(s[j]))]:
                p=(np.count_nonzero(hit&mask)+20*p)/(np.count_nonzero(risk&mask)+20)
            ps.append(p)
        want=[sum(ps),max(ps,default=0),1-np.prod(1-np.array(ps))]
        assert np.allclose(out[i],want,rtol=1e-9,atol=1e-10),(out[i],want)
    assert np.isfinite(out).all() and (out>=0).all() and (out[:,1:]<=1).all()
    return out
def run(city):
    z=read(city,180);exp=Exp(z,city,'16')
    restore(exp)
    path=ROOT/f'mobility_{city}.npz'
    if path.exists():
        with np.load(path) as f:
            assert np.array_equal(f['t'],z['t']);out=f['out']
    else:
        print(city,'calendar mobility features',flush=True);out=features(z,city);np.savez(path,t=z['t'],out=out)
    X=frame(z,city);X[['expected','max_p','p_any']]=out
    exp.pred['Mobility_independence']=out[exp.test,2]
    exp.vpred['Mobility_independence']=out[exp.val,2]
    exp.settings['Mobility_independence']={'pools':'type -> origin/type -> origin/type/4h departure bin/weekend','lambda':20,'reference':'Aug 1-7; uniform 7380s observation eligibility','formula':'1-product(1-p_i)','maximum_active_age_seconds':7199}
    exp.fit('Mobility_CatBoost',X,thread_count=3)
    exp.fit('Mobility_trigger',pd.concat([X,compact(z)],axis=1),thread_count=3)
    exp.finish([('Mobility_CatBoost','A'),('B3','Mobility_CatBoost'),('Mobility_trigger','Mobility_CatBoost'),('Mobility_trigger','C3'),('Mobility_CatBoost','Mobility_independence')],source='Yang et al., Mobility Modeling and Data-Driven Closed-Loop Prediction in Bike-Sharing Systems; adaptation, not exact reproduction',checks=12)
if __name__=='__main__':
    for city in sys.argv[1:] or cities:run(city)
