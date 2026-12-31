"""ETR-FE, post-hoc controls. Run from the project directory."""
from feature_engineering import *
from evaluation import read as _read_features
def read(city):
    return _read_features(city, H)

def train_models(city,z,models,stage,contrasts,info):
    t,y=z['t'],z['y']
    train=(t>=REF)&(t<VAL)
    valid=(t>=VAL)&(t<TEST)
    test=t>=TEST
    replay=json.loads((ROOT/'reference/replay.json').read_text())[city]
    preds={}; val={}; names={}
    for label,X in models:
        print(city,label, X.shape,flush=True)
        assert not X.columns.duplicated().any() and np.isfinite(X.values).all()
        names[label]=list(X)
        model=CatBoostClassifier(**params)
        model.fit(X.loc[train],y[train],cat_features=['o','d'])
        val[label]=float(np.mean((model.predict_proba(X.loc[valid])[:,1]-y[valid])**2))
        preds[label]=model.predict_proba(X.loc[test])[:,1]
        bs=float(np.mean((preds[label]-y[test])**2))
        print(label,bs,flush=True)
        if label in ['A','C3','B3','C1']:
            assert abs(replay[label]['brier']-bs)<1e-7, (label,bs,replay[label])
        del X,model
        gc.collect()
    res=compare(preds,y[test],(t[test]-TEST)//DAY,contrasts)
    res.update(city=city,stage=stage,post_hoc=True,features=names,validation_brier=val,params=params,
               versions=versions,info=info,bootstrap_days=30,draws=5000)
    if stage==12:
        # Cache only the two predictions used by the optional subgroup test
        folder=ROOT/'extensions'/('12_'+city+'_180')
        folder.mkdir(exist_ok=True,parents=True)
        cache=folder/'events.npz'
        np.savez(cache,t=t[test],d=z['d'][test],y=y[test],near=z['near_active'][test],A=preds['A'],B3=preds['B3'])
        write(folder/'result.json',dict(artifacts={'events.npz':digest(cache)}))
        # Average losses, not probabilities, over the three placebo draws
        losses=np.mean([(preds['Random'+str(seed)]-y[test])**2 for seed in seeds],axis=0)
        diff=(preds['C3']-y[test])**2-losses
        days=(t[test]-TEST)//DAY
        draws=np.random.default_rng(42).integers(30,size=(5000,30))
        sums=np.bincount(days,weights=diff)
        sims=sums[draws].sum(1)/np.bincount(days)[draws].sum(1)
        res['placebo_summary']=dict(mean_brier=float(losses.mean()),C3_minus_placebo=float(diff.mean()),ci95=np.quantile(sims,[.025,.975]).tolist(),days_better=int((sums<0).sum()))
        mask=info.pop('supported')
        for key,m in [('OD_seen',mask),('OD_unseen',~mask)]:
            info[key]=dict(n=int(m.sum()),brier={k:float(np.mean((v[m]-y[test][m])**2)) for k,v in preds.items()})
    write(ROOT/f'{stage}_{city}.json',res)
    return res

seeds=[42,43,44]
def controls(city,z,info):
    s,e,o,d,u,t,i=[z[k] for k in ('s','e','org','dest','triptype','t','idx')]
    A=pd.DataFrame({k:z[k] for k in original(city)['feature_sets']['A']})
    real=pd.DataFrame({k:z[k] for k in ['near_active','min_gap','same_type','mean_gap']})
    yield 'A',A
    yield 'C3',pd.concat([A,real],axis=1)
    yield 'B3',pd.DataFrame({k:z[k] for k in original(city)['feature_sets']['B']})
    yield 'Indicator',A.assign(present=(z['near_active']>0).astype(int))
    yield 'C1',A.assign(near_active=z['near_active'])
    # Only fully observed reference trips enter the duration distribution.
    ref=e<REF
    K=int(max(o.max(),d.max()))+1
    od=o.astype('int64')*K+d
    refkey=od[ref]; duration=e[ref]-s[ref]
    order=np.lexsort((duration,refkey))
    keys=refkey[order]; dur=duration[order]
    lo=keys.searchsorted(od[i]); hi=keys.searchsorted(od[i],side='right')
    hit=hi>lo
    info['supported']=hit[t>=TEST]
    info['od_support_test']=float(hit[t>=TEST].mean())
    # For unseen OD, fall back to origin, then global.
    by_o=np.lexsort((duration,o[ref]))
    orgs=o[ref][by_o]
    ol=orgs.searchsorted(o[i]); oh=orgs.searchsorted(o[i],side='right')
    pool=np.concatenate([dur,duration[by_o],np.sort(duration)])
    L=np.where(hit,lo,np.where(oh>ol,len(dur)+ol,2*len(dur)))
    N=np.where(hit,hi-lo,np.where(oh>ol,oh-ol,len(dur)))
    def quant(q):
        x=(N-1)*q
        return np.rint((pool[L+np.floor(x).astype(int)].astype(float)+pool[L+np.ceil(x).astype(int)])/2 if q==.5 else pool[L+np.rint(x).astype(int)]).astype(int)
    # Search among starts in the same origin. No destination of an active trip is used.
    ix=np.lexsort((s,o)); stride=END+5
    starts=o[ix].astype('int64')*stride+s[ix]
    base=o[i].astype('int64')*stride
    def pairs(a,b):
        left=starts.searchsorted(base+np.maximum(0,a))
        right=starts.searchsorted(base+np.minimum(t,b),side='right')
        w=np.maximum(right-left,0)
        r=np.repeat(np.arange(len(t)),w)
        k=ix[np.arange(len(r))+np.repeat(left-(np.cumsum(w)-w),w)]
        ok=e[k]>t[r]
        r,k=r[ok],k[ok]
        assert np.all(o[k]==o[i[r]]) and np.all(s[k]<=t[r])
        return r,k
    def block(age,prefix):
        center=t-age
        r,k=pairs(center-180,center+180)
        gap=np.abs(s[k]-center[r])
        assert np.all(gap<=180)
        def count(v): return np.bincount(r,weights=v,minlength=len(t))
        n=count(np.ones(len(r)))
        m=np.full(len(t),181,dtype=np.int32)
        np.minimum.at(m,r,gap)
        return pd.DataFrame({prefix+'N':n,prefix+'Min':m,prefix+'Type':count(u[k]==u[i[r]]),prefix+'Mean':count(gap)/np.maximum(1,n)})
    assert np.array_equal(block(t-s[i],'check').values,real.values)
    r,k=pairs(t-900,t)
    recent=pd.DataFrame({f'recent{x}':np.bincount(r,weights=t[r]-s[k]<=x,minlength=len(t)) for x in [180,300,900]})
    del r,k
    yield 'Recent',pd.concat([A,recent],axis=1)
    med=block(quant(.5),'med')
    yield 'Median',pd.concat([A,med],axis=1)
    for seed in seeds:
        age=pool[L+np.random.default_rng(seed).integers(N)]
        yield 'Random'+str(seed),pd.concat([A,block(age,'sim')],axis=1)
    qs=pd.concat([block(quant(.25),'q25'),med,block(quant(.75),'q75')],axis=1)
    yield 'Quartiles',pd.concat([A,qs],axis=1)
    combined=pd.concat([A,qs,recent],axis=1)
    yield 'ODRecent',combined
    yield 'ODRecentTrigger',pd.concat([combined,real],axis=1)

def run(city):
    z=read(city); info={}
    pairs=[('C3',k) for k in ['A','Median','Recent','Quartiles','ODRecent','Random42','Random43','Random44']]+[('ODRecentTrigger','ODRecent'),('Indicator','A'),('C1','Indicator'),('B3','A'),('C3','C1')]
    return train_models(city,z,controls(city,z,info),12,pairs,info)
if __name__=='__main__':
    for c in sys.argv[1:] or cities: run(c)
