"""Retrospective mechanism diagnostics; future trip ends are used only to label strata."""
from evaluation import *
def run(city):
    z=read(city,180)
    s,e,o,d,u,t,i=[z[k] for k in ('s','e','org','dest','triptype','t','idx')]
    test=t>=TEST; rows=np.flatnonzero(test)
    folder=ROOT/'events07'/city
    if not (folder/'events.npz').exists():
        folder.mkdir(parents=True,exist_ok=True)
        a=Exp(z,city,'15_replay')
        a.fit('A',frame(z,city));a.fit('B3',frame(z,city,'B'))
        old=json.loads((ROOT/'reference/replay.json').read_text())[city]
        for k in ['A','B3']:assert abs(a.brier(k)-old[k]['brier'])<1e-7
        f=folder/'events.npz'
        np.savez(f,t=t[test],d=z['d'][test],y=z['y'][test],near=z['near_active'][test],**a.pred)
        write(folder/'result.json',dict(artifacts={'events.npz':digest(f)}))
    fp=folder/'events.npz'
    assert digest(fp)==json.loads((folder/'result.json').read_text())['artifacts']['events.npz']
    with np.load(fp) as f:
        assert all(np.array_equal(f[k],z[k][test]) for k in ['t','d','y'])
        assert np.array_equal(f['near'],z['near_active'][test])
        pa,pb,y=[f[k] for k in ('A','B3','y')]
    t=t[test];i=i[test];gap0=z['min_gap'][test];n=z['near_active'][test]
    days=(t-TEST)//DAY
    # Same candidate lookup as manuscript. Read future outcomes only after constructing the candidate set.
    stride=END+360;order=np.lexsort((s,o))
    key=o[order].astype('int64')*stride+s[order];center=o[i].astype('int64')*stride+s[i]
    lo=key.searchsorted(center-180);hi=key.searchsorted(center+np.minimum(180,t-s[i]),side='right');w=hi-lo
    r=np.repeat(np.arange(len(t)),w);j=order[np.arange(len(r))+np.repeat(lo-(np.cumsum(w)-w),w)]
    keep=e[j]>t[r];r,j=r[keep],j[keep]
    assert np.array_equal(np.bincount(r,minlength=len(t)),n)
    c=(e[j]<=t[r]+H)&(d[j]==d[i[r]])
    candidate_returns=np.bincount(r,weights=c,minlength=len(t)).astype(int)
    any_returns=np.zeros(len(t),dtype=int)
    by_d=pd.DataFrame({'d':d[i]}).groupby('d').indices
    all_d=pd.DataFrame({'d':d}).groupby('d').indices
    for D,idx in by_d.items():
        times=np.sort(e[all_d[D]])
        any_returns[idx]=times.searchsorted(t[idx]+H,side='right')-times.searchsorted(t[idx],side='right')
    assert np.array_equal(any_returns>0,y.astype(bool)) and np.all(candidate_returns<=any_returns)
    other=any_returns-candidate_returns
    for k in np.random.default_rng(42).choice(len(t),100,replace=False):
        actual=(d==d[i[k]])&(e>t[k])&(e<=t[k]+H)
        cands=(o==o[i[k]])&(s<=t[k])&(np.abs(s-s[i[k]])<=180)
        assert candidate_returns[k]==np.sum(actual&cands) and any_returns[k]==actual.sum()
    la=(pa-y)**2;lb=(pb-y)**2;diff=lb-la
    draws=np.random.default_rng(42).integers(30,size=(5000,30))
    def stats(m):
        m=np.asarray(m,dtype=bool); cnt=np.bincount(days[m],minlength=30)
        if not m.any():return dict(n=0)
        ds=np.bincount(days[m],weights=diff[m],minlength=30)
        denom=cnt[draws].sum(1);keep=denom>0
        boot=ds[draws].sum(1)[keep]/denom[keep]
        return dict(n=int(m.sum()),positive=int(y[m].sum()),rate=float(y[m].mean()),candidate_return_events=int((candidate_returns[m]>0).sum()),n_returns=int(any_returns[m].sum()),n_candidate_returns=int(candidate_returns[m].sum()),A=float(la[m].mean()),B3=float(lb[m].mean()),delta=float(diff[m].mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),relative_gain_pct=float(-100*diff[m].mean()/la[m].mean()),days=int((cnt>0).sum()),days_better=int((ds<0).sum()))
    groups={}
    def split(name,items):
        assert np.all(np.sum([m for label,m in items],axis=0)==1),name
        groups[name]={label:stats(m) for label,m in items}
        assert sum(x['n'] for x in groups[name].values())==len(t)
    weekend=z['weekend'][test].astype(bool)
    roundtrip=o[i]==d[i]
    same_type=z['same_type'][test]
    split('min_gap',[('none',n==0),('0-30',(n>0)&(gap0<=30)),('31-60',(gap0>30)&(gap0<=60)),('61-120',(gap0>60)&(gap0<=120)),('121-180',(gap0>120)&(gap0<=180))])
    split('candidate_count',[(str(k),n==k) for k in range(3)]+[('3+',n>=3)])
    split('roundtrip',[('roundtrip',roundtrip),('oneway',~roundtrip)])
    split('user_type',[('subscriber',u[i]==0),('customer',u[i]==1)])
    split('same_type',[('no_candidate',n==0),('none_same',(n>0)&(same_type==0)),('some_same',(same_type>0)&(same_type<n)),('all_same',(n>0)&(same_type==n))])
    split('outcome_source',[('negative',any_returns==0),('candidate_only',(candidate_returns>0)&(other==0)),('other_only',(candidate_returns==0)&(other>0)),('both',(candidate_returns>0)&(other>0))])
    split('weekend_presence',[(f'{a}_{b}',m&k) for a,m in [('weekday',~weekend),('weekend',weekend)] for b,k in [('none',n==0),('present',n>0)]])
    split('weekend_count',[(f'{a}_{b}',m&k) for a,m in [('weekday',~weekend),('weekend',weekend)] for b,k in [('0',n==0),('1',n==1),('2',n==2),('3+',n>=3)]])
    split('weekend_roundtrip',[(f'{a}_{b}',m&k) for a,m in [('weekday',~weekend),('weekend',weekend)] for b,k in [('oneway',~roundtrip),('roundtrip',roundtrip)]])
    split('weekend', [('weekday',~weekend),('weekend',weekend)])
    split('candidate_presence',[('none',n==0),('present',n>0)])
    # Descriptive composition standardization of weekday and weekend Brier gains by candidate count.
    masks=[n==0,n==1,n==2,n>=3]
    weights=[float(m.mean()) for m in masks]
    standard={}
    for k,v in [('weekday',~weekend),('weekend',weekend)]:
        x=[stats(v&m) for m in masks]; A=sum(a*b['A'] for a,b in zip(weights,x));B=sum(a*b['B3'] for a,b in zip(weights,x))
        standard[k]=dict(A=A,B3=B,delta=B-A,gain_pct=100*(1-B/A))
    result=dict(stage=15,city=city,H=H,window=180,post_hoc=True,groups=groups,standardized_by_candidate_count=standard,weights=weights,overall=stats(np.ones(len(t),bool)),data_checks=100,versions=versions)
    write(ROOT/f'15_{city}.json',result)
    print(city, 'PASS',result['overall'],standard,flush=True)
if __name__=='__main__':
    for city in sys.argv[1:] or cities:run(city)
