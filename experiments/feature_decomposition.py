from pathlib import Path
import sys, json, hashlib, gc, time
import numpy as np
import pandas as pd
from IPython.display import display
import hybrid as h
from hybrid import (original, OUT, load, END, REF, VAL, TEST, DAY, BASE, SEED, WINDOW,
                    Meter, CatBoostClassifier, params, THREADS, evaluate, compare, versions, write)
assert __debug__ and h.ROOT == Path.cwd().resolve()
assert h.catboost.__version__ == '1.2.10'
assert h.digest(Path(h.__file__)) == '9f3b07785daef8afd89d9b1aa923775430b819ebdba9abbf2abd19dd3114982e'
seven_summary=h.require('07_ablation')
source_hash=h.digest(OUT/'07_ablation.json')
STAGE='11_relational_feature_decomposition'
BASELINES=['A','B1','B3']
NEW=['C1','C2','C3']
PAIRS=[('B1','C1'),('C1','A'),('C2','C1'),('C3','C2'),('B1','C3'),('B1','A'),('B3','B1'),('B3','A')]
results={}
print(versions,OUT)


def decompose(city):
    H=180
    old=original(city)
    ref,_,saved=h.seven(city)
    assert ref['metrics']==seven_summary[city]['metrics']
    assert ref['features']==seven_summary[city]['features']
    assert ref['window']==WINDOW==ref['horizon']==H
    assert ref['params']==params and ref['bootstrap_draws']==5000 and ref['seed']==SEED==42
    print(city,flush=True)
    start=time.perf_counter()
    trips=load(city)

    s, e, org, dest, casual = [trips[c].to_numpy(dtype='int32') for c in ['s','e','o','d','casual']]
    # Identifiers allocate array slots only. No frequency estimates use future data.
    K = int(max(org.max(),dest.max()))+1
    mark = 2*org + casual

    audit = dict(august_starts=int((s<TEST).sum()),september_starts=int((s>=TEST).sum()),
                 carried_in=int(((s<TEST)&(e>=TEST)).sum()),open_at_end=int((e>=END).sum()))
    def anchors_and_history():
        events = trips.loc[trips.e < END].sort_values(['d','e','trip_id'])
        events = events.assign(batch=events.groupby(['d','e']).trip_id.transform('size'))
        a = events.drop_duplicates(['d','e']).copy()
        a['idx'] = a.index
        a = a.sort_values('e',kind='stable',ignore_index=True)
        t = a.e.to_numpy()
        stop = np.select([t<REF,t<VAL,t<TEST],[REF,VAL,TEST],default=END)
        a = a.loc[t+H<stop].reset_index(drop=True)
        t = a.e.to_numpy()
        history = {}
        for direction, stations, times in [('in',dest,e),('out',org,s)]:
            streams = pd.DataFrame({'station':stations,'time':times}).groupby('station').indices
            counts = {m:np.zeros(len(t),dtype='int32') for m in (3,5,15,30,60)}
            since = np.zeros(len(t),dtype='int32')
            for station, positions in a.groupby('d').indices.items():
                stream = np.sort(times[streams.get(station, np.empty(0,dtype=int))])
                now = t[positions]
                right = stream.searchsorted(now,side='left')
                prev = np.r_[-2*DAY,stream][right]
                since[positions] = np.minimum(now-prev,DAY)
                for minutes in counts:
                    counts[minutes][positions] = right-stream.searchsorted(now-60*minutes)
            history.update({f'{direction}_{m}m':vals for m,vals in counts.items()})
            history[direction+'_since'] = since
        x = a[['o','d','casual','batch']].copy()
        x['duration'] = t-a.s.to_numpy()
        x['roundtrip'] = (x.o==x.d).astype('int8')
        x['weekday'] = (t//DAY + BASE.dayofweek)%7
        x['weekend'] = (x.weekday>=5).astype('int8')
        x['hour'] = t%DAY//3600
        x['clock_sin'] = np.sin(2*np.pi*(t%DAY)/DAY)
        x['clock_cos'] = np.cos(2*np.pi*(t%DAY)/DAY)
        x = pd.concat([x,pd.DataFrame(history)],axis=1)
        return a,x

    anchors, classic = anchors_and_history()
    t = anchors.e.to_numpy(dtype='int32')
    idx = anchors.idx.to_numpy()

    def labels_for(start,stop,mask):
        # Keep events in the last H seconds as possible outcomes.
        period = trips.loc[(trips.e>=start)&(trips.e<stop),['d','e']]
        unique = period.drop_duplicates().sort_values(['d','e'])
        next_time = unique.groupby('d').e.shift(-1)
        labels = (next_time-unique.e<=H).astype('int8')
        lookup = pd.Series(labels.to_numpy(),index=pd.MultiIndex.from_frame(unique))
        locations = pd.MultiIndex.from_frame(anchors.loc[mask,['d','e']])
        result = lookup.reindex(locations)
        assert not result.isna().any()
        return result.to_numpy(dtype='int8')

    reference = t<REF
    train = (t>=REF)&(t<VAL)
    valid = (t>=VAL)&(t<TEST)
    test = t>=TEST
    evaluation = valid|test
    assert (t[reference]+H<REF).all() and (t[train]+H<VAL).all()
    assert (t[valid]+H<TEST).all() and (t[test]+H<END).all()
    assert not anchors.duplicated(['d','e']).any()
    assert np.array_equal(np.unique(t[test]//DAY),np.arange(31,61))
    y = np.full(len(t),-1,dtype='int8')
    y[~test] = labels_for(0,TEST,~test)
    for name,mask in [('reference',reference),('train',train),('validation',valid)]:
        audit[name] = dict(n=int(mask.sum()),positive=int(y[mask].sum()),rate=float(y[mask].mean()))
        assert 0<audit[name]['rate']<1
        print(name,audit[name])
    n_valid = int(valid.sum())
    assert (y[test]==-1).all()
    print('Test tahmin anı sayısı',int(test.sum()))
    AGES, PRIOR = 120, 20.0

    def fit_landmarks():
        ids = np.flatnonzero(s<REF)
        finished = ids[e[ids]<REF]
        mapping = np.zeros((2*K,K),dtype='int32')
        observed = np.unique(mark[finished]*K+dest[finished])
        mapping.flat[observed] = np.arange(1,len(observed)+1)
        hits = np.zeros((AGES,len(observed)+1),dtype='int32')
        risk = np.zeros((AGES,2*K),dtype='int32')
        background = np.zeros((AGES,2,K),dtype='float32')
        for minute in range(AGES):
            age = 60*minute
            at_risk = ids[(s[ids]+age+H<REF) & (e[ids]>s[ids]+age)]
            arrived = at_risk[e[at_risk]<=s[at_risk]+age+H]
            risk[minute] = np.bincount(mark[at_risk], minlength=2*K)
            hits[minute] = np.bincount(mapping[mark[arrived],dest[arrived]],minlength=hits.shape[1])
            counts = np.bincount(casual[arrived]*K+dest[arrived], minlength=2*K).reshape(2,K)
            totals = np.bincount(casual[at_risk],minlength=2)[:,None]
            background[minute] = counts/np.maximum(totals,1)
        assert hits[:,0].sum()==0
        return mapping,hits,risk,background

    mapping,hits,risk,background = fit_landmarks()

    def individual_probability(trip,age,target):
        m = np.minimum(age//60, AGES-1)
        key = mark[trip]
        numerator = hits[m,mapping[key,target]] + PRIOR*background[m,casual[trip],target]
        return np.where(age<AGES*60, numerator/(risk[m,key]+PRIOR), 0.0)

    def active_summary():
        result = np.zeros((len(t),5),dtype='float32')
        starts = s.searchsorted(t,side='right')
        ends = np.sort(e).searchsorted(t,side='right')
        for day in range(7,END//DAY):
            lo,hi = t.searchsorted([day*DAY,(day+1)*DAY])
            for left in range(lo,hi,256):
                right = min(left+256,hi)
                now = t[left:right]
                # A trip is observed as open exactly when its start has occurred and no end has arrived.
                first = s.searchsorted(now[0]-AGES*60,side='right')
                last = starts[right-1]
                pool = np.arange(first,last)
                pool = pool[e[pool]>now[0]]
                age = now[:,None]-s[pool]
                row,col = np.nonzero((age>=0)&(age<AGES*60)&(e[pool]>now[:,None]))
                ids = pool[col]
                p = individual_probability(ids,age[row,col],dest[idx[left+row]])
                out = result[left:right]
                out[:,0] = np.bincount(row,minlength=len(now))
                out[:,1] = np.bincount(row,weights=p,minlength=len(now))
                np.maximum.at(out[:,2],row,p)
                log_none = np.bincount(row,weights=np.log1p(-p.clip(0,1-1e-12)),minlength=len(now))
                out[:,3] = -np.expm1(log_none)
                out[:,4] = np.bincount(row,weights=org[ids]==org[idx[left+row]],minlength=len(now))
            if day in (7,14,21,30,37,44,51,60):
                print('Aktif yolculuklar işlendi ·',(BASE+pd.Timedelta(days=day)).date(),flush=True)
        frame = pd.DataFrame(result,columns=['active_2h','expected','max_p','p_any','active_origin_2h'])
        frame['active_long'] = starts-ends-frame.active_2h
        assert (frame.loc[~reference,'active_long']>=0).all()
        return frame

    individual = active_summary()
    A = pd.concat([classic,individual],axis=1)
    print('A',A.loc[~reference].shape)
    base_time=time.perf_counter()-start
    start=time.perf_counter()
    def find_candidates():
        order = np.lexsort((s,org))
        key = org[order].astype('int64')*(END+2*WINDOW)+s[order]
        center = org[idx].astype('int64')*(END+2*WINDOW)+s[idx]
        lo = key.searchsorted(center-WINDOW)
        hi = key.searchsorted(center+np.minimum(WINDOW,t-s[idx]),side='right')
        widths = hi-lo
        row = np.repeat(np.arange(len(t)),widths)
        offset = np.arange(len(row))-np.repeat(np.cumsum(widths)-widths,widths)
        other = order[lo[row]+offset]
        active = e[other]>t[row]
        row,other = row[active],other[active]
        assert np.all(s[other]<=t[row]) and np.all(org[other]==org[idx[row]])
        assert np.all(e[other]>t[row]) and np.all(other!=idx[row])
        return row,other

    row,other = find_candidates()
    anchor_id = idx[row]
    gap = np.abs(s[other]-s[anchor_id])
    assert gap.max()<=WINDOW
    pair_type = 2*casual[anchor_id]+casual[other]
    gap_bin = np.searchsorted([30,60,120],gap)
    pair_key = 4*gap_bin+pair_type
    p_ind = individual_probability(other,t[row]-s[other],dest[anchor_id])

    def fit_pair_effect():
        r = reference[row]
        obs = other[r]
        origin_time = t[row[r]]
        assert np.all(origin_time+H<REF)
        # These labels are evaluated only within the historical reference week.
        outcome = (e[obs]<=origin_time+H)&(dest[obs]==dest[anchor_id[r]])
        n = np.bincount(pair_key[r],minlength=16)
        observed = np.bincount(pair_key[r],weights=outcome,minlength=16)
        expected = np.bincount(pair_key[r],weights=p_ind[r],minlength=16)
        return (observed-expected)/(n+50), n

    delta,support = fit_pair_effect()
    p_cond = np.clip(p_ind+delta[pair_key],0,1)
    def grouped(values):
        return np.bincount(row,weights=values,minlength=len(t))

    near = grouped(np.ones(len(row)))
    min_gap = np.full(len(t),WINDOW+1,dtype='int32')
    np.minimum.at(min_gap,row,gap)
    group = pd.DataFrame({'near_active':near,'min_gap':min_gap,
                          'same_type':grouped(casual[other]==casual[anchor_id]),
                          'mean_gap':grouped(gap)/np.maximum(1,near),
                          'candidate_individual':grouped(p_ind),
                          'conditional_sum':grouped(p_cond),
                          'excess':grouped(p_cond-p_ind)})
    for seconds in (30,60,120):
        group[f'near_{seconds}'] = grouped(gap<=seconds)
    print('Geçmiş hafta aday çift sayısı',int(support.sum()))
    print('Aday bulunan doğrulama anı oranı',round(float((near[valid]>0).mean()),4))
    assert support.sum()>0
    del row,other,anchor_id,gap,pair_type,gap_bin,pair_key,p_ind,p_cond,min_gap
    group_time=time.perf_counter()-start
    def check_events():
        rng = np.random.default_rng(SEED)
        for j in rng.choice(np.flatnonzero(~reference),size=100,replace=False):
            k = idx[j]
            expected = (org==org[k])&(np.abs(s-s[k])<=WINDOW)&(s<=t[j])&(e>t[j])
            assert int(expected.sum())==near[j]
            if not test[j]:
                target = (dest==dest[k])&(e>t[j])&(e<=t[j]+H)
                assert bool(y[j])==bool(target.any())
            assert classic.at[j,'in_15m']==int(((dest==dest[k])&(e>=t[j]-900)&(e<t[j])).sum())
            opened = (s<=t[j])&(e>t[j])&(s>t[j]-AGES*60)
            assert individual.at[j,'active_2h']==int(opened.sum())
        assert np.isfinite(A.loc[~reference].to_numpy()).all()
        assert np.isfinite(group.loc[~reference].to_numpy()).all()

    check_events()
    print('100 tahmin anında doğrudan sayım kontrolleri geçti.')


    full=pd.concat([A,group],axis=1)
    assert list(full)==old['feature_sets']['B'] and list(A)==old['feature_sets']['A']

    assert list(A)==ref['features']['A'] and list(full)==ref['features']['B3']
    groups={'C1':['near_active'],'C2':['near_active','min_gap','mean_gap'],
            'C3':['near_active','min_gap','same_type','mean_gap']}
    sets={name:list(A)+added for name,added in groups.items()}
    assert list(map(len,sets.values()))==[30,32,33]
    assert sets['C3']+['near_30','near_60','near_120']==ref['features']['B1']
    for name,cols in sets.items():
        assert cols==[k for k in full if k in cols]
    assert np.array_equal(saved['t'],t[test]) and np.array_equal(saved['d'],dest[idx[test]])
    assert np.array_equal(saved['near'],near[test])
    probabilities={}
    costs={}
    for name,cols in sets.items():
        gc.collect()
        with Meter() as fit:
            model=CatBoostClassifier(**params)
            model.fit(full.loc[train,cols],y[train],cat_features=['o','d'])
        with Meter() as pred:
            probabilities[name]=model.predict_proba(full.loc[evaluation,cols],thread_count=THREADS)[:,1]
        costs[name]=dict(fit=fit.stats,predict=pred.stats)
        del model
        print(name,round(fit.stats['seconds'],2),'s',flush=True)
    august={k:evaluate(v[:n_valid],y[valid]) for k,v in probabilities.items()}
    assert (y[test]==-1).all()
    target = labels_for(TEST,END,test)
    assert set(np.unique(target))=={0,1}
    test_ids = np.flatnonzero(test)
    for pos in np.random.default_rng(SEED).choice(len(test_ids),size=100,replace=False):
        j = test_ids[pos]
        match = (dest==dest[idx[j]])&(e>t[j])&(e<=t[j]+H)
        assert bool(target[pos])==bool(match.any())
    audit['test'] = dict(n=len(target),positive=int(target.sum()),rate=float(target.mean()),
                         eligible_with_candidate=int((near[test]>0).sum()))

    days=(t[test]-TEST)//DAY
    probs={k:v[n_valid:] for k,v in probabilities.items()}

    assert np.array_equal(saved['y'],target) and audit==ref['audit']
    for key in BASELINES:
        probs[key]=saved[key]
        sets[key]=ref['features'][key]
        august[key]=ref['august_metrics'][key]
    order=['A','C1','C2','C3','B1','B3']
    result=compare({k:probs[k] for k in order},target,days,PAIRS)
    for key in BASELINES:
        for metric,v in result['metrics'][key].items():
            assert np.isclose(v,ref['metrics'][key][metric],rtol=0,atol=1e-7)
        assert np.allclose([v[key] for v in result['daily']],[v[key] for v in ref['daily']],atol=1e-10,rtol=0)
    b={k:v['brier'] for k,v in result['metrics'].items()}
    result.update(city=city,stage=STAGE,post_hoc=True,primary='B1_minus_C1',
        source07_sha256=source_hash,script_sha256=h.digest(Path(h.__file__)),reference_sha256=old['sha256'],
        test_event_sha256=ref['artifacts']['events.npz'],audit=audit,seed=SEED,versions=versions,
        params=params,window=WINDOW,horizon=H,bootstrap_draws=5000,features=sets,
        reused_from_07=BASELINES,fitted=NEW,august_metrics=august,costs=costs,
        count_share_pct=100*(b['A']-b['C1'])/(b['A']-b['B1']) if b['A']!=b['B1'] else None)
    return result

def run11(city):
    path=OUT/f'11_{city}_180.json'
    if path.exists():
        r=json.loads(path.read_text(encoding='utf8'))
        assert r['stage']==STAGE and r['city']==city and r['source07_sha256']==source_hash
        assert r['script_sha256']==h.digest(Path(h.__file__)) and r['params']==params
        print('Tamamlanan şehir okundu',city)
    else:
        gc.collect()
        r=decompose(city)
        write(path,r)
        gc.collect()
    display(pd.DataFrame(r['metrics']).T.round(7))
    display(pd.DataFrame(r['comparisons']).T)
    return r


results['Chicago']=run11('Chicago')

results['Boston']=run11('Boston')

assert set(results)==set(h.cities)
for city,r in results.items():
    assert r['source07_sha256']==source_hash
    print(city,'B1 − C1',r['comparisons']['B1_minus_C1'])
    print('C1 payı (%)',r['count_share_pct'])
report=h.save_report(STAGE,results)
assert h.require(STAGE)==results
