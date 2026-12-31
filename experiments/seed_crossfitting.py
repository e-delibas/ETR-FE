"""Stage 18: original CatBoost seed stability and reference-week cross-fitting."""
from evaluation import *
SEEDS=(42,43,44)
def crossfit(z):
    s,e,o,d,u,t,idx=(z[k] for k in ('s','e','org','dest','triptype','t','idx'))
    K=int(max(o.max(),d.max()))+1; mark=2*o+u
    days=s//DAY; ids=np.flatnonzero(s<REF)
    def landmark(exclude=None):
        train=ids if exclude is None else ids[days[ids]!=exclude]
        finished=train[e[train]<REF]
        mapping=np.zeros((2*K,K),dtype='int32')
        observed=np.unique(mark[finished]*K+d[finished])
        mapping.flat[observed]=np.arange(1,len(observed)+1)
        hits=np.zeros((120,len(observed)+1),dtype='int32')
        risk=np.zeros((120,2*K),dtype='int32')
        bg=np.zeros((120,2,K),dtype='float32')
        for m in range(120):
            a=60*m; at=train[(s[train]+a+H<REF)&(e[train]>s[train]+a)]
            hit=at[e[at]<=s[at]+a+H]
            risk[m]=np.bincount(mark[at],minlength=2*K)
            hits[m]=np.bincount(mapping[mark[hit],d[hit]],minlength=hits.shape[1])
            counts=np.bincount(u[hit]*K+d[hit],minlength=2*K).reshape(2,K)
            bg[m]=counts/np.maximum(np.bincount(u[at],minlength=2)[:,None],1)
        assert hits[:,0].sum()==0
        if exclude is not None:assert not (days[train]==exclude).any()
        return mapping,hits,risk,bg,len(train)
    def prob(model,j,age,D):
        mapping,hits,risk,bg,_=model
        m=np.minimum(age//60,119);key=mark[j]
        return np.where(age<7200,(hits[m,mapping[key,D]]+20.*bg[m,u[j],D])/(risk[m,key]+20.),0.)
    order=np.lexsort((s,o));key=o[order].astype('int64')*(END+360)+s[order]
    center=o[idx].astype('int64')*(END+360)+s[idx]
    lo=key.searchsorted(center-WINDOW);hi=key.searchsorted(center+np.minimum(WINDOW,t-s[idx]),side='right')
    w=hi-lo;row=np.repeat(np.arange(len(t)),w);j=order[np.arange(len(row))+np.repeat(lo-(np.cumsum(w)-w),w)]
    mask=e[j]>t[row];row,j=row[mask],j[mask]
    anchor=idx[row];gap=np.abs(s[j]-s[anchor]);age=t[row]-s[j];D=d[anchor]
    assert (age>=0).all() and (gap<=WINDOW).all() and (o[j]==o[anchor]).all()
    pk=4*np.searchsorted([30,60,120],gap)+2*u[anchor]+u[j]
    R=t[row]<REF;rr=np.flatnonzero(R)
    assert (t[row[rr]]+H<REF).all() and (days[j[rr]]<7).all()
    n=np.bincount(pk[rr],minlength=16)
    ypair=(e[j[rr]]<=t[row[rr]]+H)&(d[j[rr]]==D[rr])
    observed=np.bincount(pk[rr],weights=ypair,minlength=16)
    full=landmark();p=prob(full,j,age,D);del full
    oof=np.full(len(rr),np.nan);folds=[]
    for fold in range(7):
        f=days[j[rr]]==fold;ii=rr[f];model=landmark(fold)
        oof[f]=prob(model,j[ii],age[ii],D[ii])
        folds.append(dict(day=fold+1,pairs=int(f.sum()),held_out_trips=int((days[ids]==fold).sum()),nuisance_train_trips=model[-1]))
        del model
    assert np.isfinite(oof).all() and sum(x['pairs'] for x in folds)==len(rr)
    expected_full=np.bincount(pk[rr],weights=p[rr],minlength=16)
    expected_oof=np.bincount(pk[rr],weights=oof,minlength=16)
    delta=(observed-expected_full)/(n+50);delta_cf=(observed-expected_oof)/(n+50)
    grouped=lambda x:np.bincount(row,weights=x,minlength=len(t))
    fit=np.clip(p+delta[pk],0,1);fit_cf=np.clip(p+delta_cf[pk],0,1)
    for col,v in [('near_active',grouped(np.ones(len(row)))),('candidate_individual',grouped(p)),('conditional_sum',grouped(fit)),('excess',grouped(fit-p))]:
        assert np.allclose(z[col],v,atol=1e-7,rtol=1e-7),(col,float(np.max(np.abs(z[col]-v))))
    X=dict(conditional_sum=grouped(fit_cf),excess=grouped(fit_cf-p))
    groups=[dict(gap_bin=i//4,pair_type=i%4,n=int(n[i]),observed=int(observed[i]),expected_in_sample=float(expected_full[i]),expected_oof=float(expected_oof[i]),delta_in_sample=float(delta[i]),delta_oof=float(delta_cf[i])) for i in range(16)]
    # Only the two correction-dependent columns change. Reference labels are never used as classifier inputs.
    summary=dict(folds=folds,groups=groups,reference_pairs=int(n.sum()),pair_positive=int(observed.sum()),mean_individual_p_in_sample=float(p[rr].mean()),mean_individual_p_oof=float(oof.mean()),max_abs_delta_change=float(np.max(np.abs(delta_cf-delta))),n_cf_changed_pairs=int(np.sum(fit_cf!=fit)),candidate_replay='PASS: near_active, candidate_individual, conditional_sum, excess')
    return X,summary

def restore42(ex,A,B):
    folder=ROOT/'frozen_models'/ex.city;path=folder/'events.npz';z=ex.z
    old=json.loads((ROOT/'reference/replay.json').read_text())[ex.city]
    if path.exists() and (folder/'result.json').exists():
        assert digest(path)==json.loads((folder/'result.json').read_text())['artifacts']['events.npz']
        with np.load(path) as f:
            assert all(np.array_equal(f[k],z[k][ex.test]) for k in ['t','d','y'])
            for k in ['A','B3']:
                ex.pred[k+'_42']=f[k];ex.settings[k+'_42']={'source':'verified original 07 replay','seed':42}
    elif (folder/'result.json').exists() and all((folder/(k+'.cbm')).exists() for k in ['A','B3']):
        artifacts=json.loads((folder/'result.json').read_text())['artifacts']
        for k,X in [('A',A),('B3',B)]:
            p=folder/(k+'.cbm');assert digest(p)==artifacts[p.name]
            m=CatBoostClassifier();m.load_model(str(p));assert list(X)==m.feature_names_
            ex.pred[k+'_42']=m.predict_proba(X.loc[ex.test])[:,1]
            ex.vpred[k+'_42']=m.predict_proba(X.loc[ex.val])[:,1]
            ex.settings[k+'_42']={'source':'checksum-verified original 07 model','seed':42}
    else:
        for k,X in [('A',A),('B3',B)]:ex.fit(k+'_42',X,random_seed=42)
    for k in ['A','B3']:assert abs(ex.brier(k+'_42')-old[k]['brier'])<1e-7
def run(city):
    z=read(city,180);ex=Exp(z,city,'18');A=frame(z,city);B=frame(z,city,'B')
    restore42(ex,A,B)
    X,cf=crossfit(z);CF=B.copy()
    for k,v in X.items(): CF[k]=v
    assert all(np.array_equal(B[k],CF[k]) for k in B if k not in X)
    print(city,'crossfit reference pairs',cf['reference_pairs'],'max abs delta change',cf['max_abs_delta_change'],flush=True)
    write(ROOT/f'cf_{city}.json',cf)
    contrasts=[]
    for seed in SEEDS:
        if seed!=42:
            for name,X in [('A',A),('B3',B)]:ex.fit(f'{name}_{seed}',X,random_seed=seed)
        contrasts.append((f'B3_{seed}',f'A_{seed}'))
    ex.fit('B3_CF_42',CF,random_seed=42)
    contrasts.extend([('B3_CF_42','A_42'),('B3_CF_42','B3_42')])
    stats={}
    for name in ['A','B3']:
        s=[ex.brier(f'{name}_{seed}') for seed in SEEDS]
        stats[name]=dict(brier=s,mean=float(np.mean(s)),sample_sd=float(np.std(s,ddof=1)),min=min(s),max=max(s))
    gains=[100*(1-ex.brier(f'B3_{seed}')/ex.brier(f'A_{seed}')) for seed in SEEDS]
    stats['relative_gain_pct']=dict(values=gains,mean=float(np.mean(gains)),sample_sd=float(np.std(gains,ddof=1)))
    ex.finish(contrasts,seeds=list(SEEDS),seed_summary=stats,crossfit=cf,protocol='leave-one-departure-day-out nuisance fit within reference week; full-week deployment probabilities, only delta replaced; fixed seed 42 for cross-fitting')
if __name__=='__main__':
    for city in sys.argv[1:] or cities:run(city)
