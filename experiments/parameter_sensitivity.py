from evaluation import *
WINDOWS=(30,60,120,180,300,600)
LAMBDAS=(5,20,50,100)
ALPHAS=(10,50,100,200)
def data(z):
    s,e,o,d,u,t,i=[z[k] for k in ('s','e','org','dest','triptype','t','idx')]
    K=int(max(o.max(),d.max()))+1; mark=2*o+u
    ids=np.flatnonzero(s<REF); finished=ids[e[ids]<REF]
    mapping=np.zeros((2*K,K),dtype='int32')
    observed=np.unique(mark[finished]*K+d[finished]); mapping.flat[observed]=np.arange(1,len(observed)+1)
    hits=np.zeros((120,len(observed)+1),dtype='int32'); risk=np.zeros((120,2*K),dtype='int32'); bg=np.zeros((120,2,K),dtype='float32')
    for m in range(120):
        age=60*m
        rr=ids[(s[ids]+age+H<REF)&(e[ids]>s[ids]+age)]
        a=rr[e[rr]<=s[rr]+age+H]
        risk[m]=np.bincount(mark[rr],minlength=2*K)
        hits[m]=np.bincount(mapping[mark[a],d[a]],minlength=hits.shape[1])
        bg[m]=np.bincount(u[a]*K+d[a],minlength=2*K).reshape(2,K)/np.maximum(np.bincount(u[rr],minlength=2)[:,None],1)
    def individual(j,age,target,prior):
        m=np.minimum(age//60,119)
        key=mark[j]
        return np.where(age<7200,(hits[m,mapping[key,target]]+prior*bg[m,u[j],target])/(risk[m,key]+prior),0.)
    def active_summaries():
        out={prior:np.zeros((len(t),3),dtype='float32') for prior in LAMBDAS}
        # Same blocks and dtype as base14. Repeat probability summaries with alternate prior weights.
        starts=s.searchsorted(t,side='right')
        for day in range(7,END//DAY):
            lo,hi=t.searchsorted([day*DAY,(day+1)*DAY])
            for left in range(lo,hi,256):
                right=min(left+256,hi);now=t[left:right]
                pool=np.arange(s.searchsorted(now[0]-7200,side='right'),starts[right-1]);pool=pool[e[pool]>now[0]]
                age=now[:,None]-s[pool];r,c=np.nonzero((age>=0)&(age<7200)&(e[pool]>now[:,None]))
                js=pool[c];ages=age[r,c];target=d[i[left+r]]
                for prior,v in out.items():
                    p=individual(js,ages,target,prior); a=v[left:right]
                    a[:,0]=np.bincount(r,weights=p,minlength=len(now))
                    np.maximum.at(a[:,1],r,p)
                    a[:,2]=-np.expm1(np.bincount(r,weights=np.log1p(-p.clip(0,1-1e-12)),minlength=len(now)))
            if day%14==0:print('Prior day',day,flush=True)
        return out
    ordered=np.lexsort((s,o)); stride=END+1200
    keys=o[ordered].astype('int64')*stride+s[ordered]; center=o[i].astype('int64')*stride+s[i]
    lo=keys.searchsorted(center-600); hi=keys.searchsorted(center+np.minimum(600,t-s[i]),side='right')
    w=hi-lo
    r=np.repeat(np.arange(len(t)),w); j=ordered[np.arange(len(r))+np.repeat(lo-(np.cumsum(w)-w),w)]
    ok=e[j]>t[r];r,j=r[ok],j[ok]
    gap=np.abs(s[j]-s[i[r]])
    assert gap.max()<=600 and np.all(s[j]<=t[r]) and np.all(o[j]==o[i[r]])
    def block(w=180,prior=20,alpha=50,bins=(30,60,120)):
        use=gap<=w; rr,jj,gg=r[use],j[use],gap[use]
        pair_type=2*u[i[rr]]+u[jj]
        group=4*np.searchsorted(bins,gg)+pair_type
        pp=individual(jj,t[rr]-s[jj],d[i[rr]],prior)
        ref=t[rr]<REF
        y=(e[jj[ref]]<=t[rr[ref]]+H)&(d[jj[ref]]==d[i[rr[ref]]])
        n=np.bincount(group[ref],minlength=16)
        delta=(np.bincount(group[ref],weights=y,minlength=16)-np.bincount(group[ref],weights=pp[ref],minlength=16))/(n+alpha)
        adjusted=np.clip(pp+delta[group],0,1)
        def count(x):return np.bincount(rr,weights=x,minlength=len(t))
        near=count(np.ones(len(rr))); mg=np.full(len(t),w+1,dtype='int32');np.minimum.at(mg,rr,gg)
        G=pd.DataFrame(dict(near_active=near,min_gap=mg,same_type=count(u[jj]==u[i[rr]]),mean_gap=count(gg)/np.maximum(near,1),candidate_individual=count(pp),conditional_sum=count(adjusted),excess=count(adjusted-pp)))
        for cut in (30,60,120):
            # constant zero for redundant cut as in notebook 04
            G[f'near_{cut}']=count(gg<=cut) if cut<w else np.zeros(len(t))
        return G,n,delta
    return block,active_summaries

def run(city):
    z=read(city,180);e=Exp(z,city,14);A=frame(z,city);B=frame(z,city,'B')
    block,active_summaries=data(z)
    b0,support,delta=block()
    assert np.allclose(b0.values,B[b0.columns].values,atol=1e-10,rtol=1e-10)
    old=json.loads((ROOT/'reference/replay.json').read_text())[city]
    e.fit('A',A);e.fit('W180',B)
    assert abs(e.brier('A')-old['A']['brier'])<1e-7 and abs(e.brier('W180')-old['B3']['brier'])<1e-7
    metadata={}; contrasts=[]
    for w in WINDOWS:
        g,n,dd=block(w=w)
        metadata[str(w)]={'reference_pairs':int(n.sum()),'validation_coverage':float((g.near_active[e.val]>0).mean()),'test_coverage':float((g.near_active[e.test]>0).mean())}
        if w!=180:
            e.fit('W'+str(w),pd.concat([A,g],axis=1))
            contrasts.append(('W'+str(w),'W180'))
    for a in ALPHAS:
        if a==50:continue
        g,_,_=block(alpha=a);k='Alpha'+str(a)
        e.fit(k,pd.concat([A,g],axis=1));contrasts.append((k,'W180'))
    for label,bins in [('BinsNarrow',(15,45,90)),('BinsWide',(45,90,135))]:
        g,_,_=block(bins=bins);e.fit(label,pd.concat([A,g],axis=1));contrasts.append((label,'W180'))
    priors=active_summaries()
    assert np.array_equal(priors[20][z['t']>=REF],A[['expected','max_p','p_any']].values[z['t']>=REF])
    for prior in LAMBDAS:
        if prior==20:continue
        X=A.copy()
        for j,c in enumerate(['expected','max_p','p_any']):X[c]=priors[prior][:,j]
        k='A_Lambda'+str(prior);e.fit(k,X)
        g,_,_=block(prior=prior);q='B_Lambda'+str(prior);e.fit(q,pd.concat([X,g],axis=1))
        contrasts.extend([(k,'A'),(q,k),(q,'W180')])
    # No tuning on September. These are one-at-a-time sensitivity tests, not grid optimization.
    for label,kw in [('Depth4',{'depth':4}),('Depth8',{'depth':8}),('Iter150',{'iterations':150}),('Iter400',{'iterations':400})]:
        e.fit(label,B,**kw);contrasts.append((label,'W180'))
    selected=min(['W'+str(w) for w in WINDOWS],key=lambda k:e.brier(k,True))
    e.finish(contrasts+[('W'+str(w),'A') for w in WINDOWS],windows=metadata,original_window=180,validation_best_window=selected,parameters=dict(w=list(WINDOWS),lambda_values=list(LAMBDAS),alpha=list(ALPHAS),bins=[[15,45,90],[30,60,120],[45,90,135]]))
if __name__=='__main__':
    import fcntl
    force='--force' in sys.argv
    for city in [a for a in sys.argv[1:] if a!='--force'] or cities:
        with (ROOT/f'14_{city}.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if (ROOT/f'14_{city}.json').exists() and not force:
                print(city,'completed report exists; use --force for a fresh rerun')
            else:
                run(city)

