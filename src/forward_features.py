"""19: forward October feature replay. Adapted from unchanged base14.py."""
import gc,sys,threading
import psutil
from scipy.optimize import minimize
from scipy.special import expit,logit
from catboost import Pool
from pathlib import Path
import hashlib, json, os, time, zipfile, tempfile, shutil, urllib.request, platform
import numpy as np
import pandas as pd
import sklearn, catboost
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from IPython.display import display

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'extensions'
OUT.mkdir(exist_ok=True)
DAY, H, WINDOW = 86400, 180, 180
REF, VAL, TEST, OCT, END = 7*DAY, 21*DAY, 31*DAY, 61*DAY, 92*DAY
BASE = pd.Timestamp('2019-08-01')
SEED = 42
THREADS = min(4, os.cpu_count() or 1)
versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, catboost=catboost.__version__)
ARCHIVE = ROOT / 'Divvy_Trips_2019_Q3.zip'
DIV_URL = 'https://divvy-tripdata.s3.amazonaws.com/' + ARCHIVE.name
SHA = '5f4423f41ec7f4c004c55e05b9d510baaed25db63554c7df3da0879677f8f3da'
Q4 = ROOT/'Divvy_Trips_2019_Q4.zip'
Q4SHA='71160ef9a5803f107547aa95791c842b409fdf99f2fbdfe137ea120bbb157004'
URL = 'https://s3.amazonaws.com/hubway-data/'
hashes = {'201908-bluebikes-tripdata.zip':'ff089f1a43affee2cddd65e3b3839a35717b1e44afdc1aa33cac8460bbba75c9',
          '201909-bluebikes-tripdata.zip':'559bfa0c381e54fa11c96a369f9bfdc2360827eefbe45ac1fb1381b47d43367a',
          '201910-bluebikes-tripdata.zip':'0f9e9983ad265f019f80cef8928ac09ceb7d819c4ca018fb8116738de583d90f'}
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def get_archive(ARCHIVE,URL,SHA):
    if ARCHIVE.exists():
        if digest(ARCHIVE) != SHA:
            raise ValueError(f'Arşiv SHA-256 eşleşmedi. Dosyayı kontrol edin: {ARCHIVE}')
        return
    print('İndiriliyor', URL, flush=True)
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urllib.request.urlopen(URL, timeout=90) as src, tmp.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            if digest(tmp) != SHA:
                raise IOError('Eksik veya farklı arşiv.')
            tmp.replace(ARCHIVE)
            return
        except OSError as exc:
            if attempt == 2:
                raise RuntimeError(f'Arşivi elle {ARCHIVE} konumuna indirin. {URL}') from exc
            time.sleep(2 + attempt)
        finally:
            tmp.unlink(missing_ok=True)


REFS={'06_bluebikes_replication.json': '88b80dd6900dd01c6f9ea6c4627ccd48dd98af071aeb95d8d641da76cdd112d4', '05_divvy_temporal_test.json': '44484ed968c7e98742c54dc36be091132ffac993fcd20d25ee7c2a356badadb7'}

cities=['Chicago','Boston']
def original(city):
    f=ROOT/'reference'/next(n for n in REFS if n.startswith('05' if city=='Chicago' else '06'))
    assert digest(f)==REFS[f.name],f
    return json.loads(f.read_text(encoding='utf8'))
def write(f,d):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(f)
def load(city):
    assert city in cities
    if city=='Chicago':
        get_archive(ARCHIVE,DIV_URL,SHA)
        get_archive(Q4,"https://divvy-tripdata.s3.amazonaws.com/"+Q4.name,Q4SHA)
        return chicago()
    return boston()
def chicago():
    cols = ['trip_id','start_time','end_time','from_station_id','to_station_id','usertype']
    chunks = []
    for archive,months in [(ARCHIVE,('2019-08-','2019-09-')),(Q4,('2019-10-',))]:
        with zipfile.ZipFile(archive) as z, z.open(archive.stem+'.csv') as f:
            for part in pd.read_csv(f,usecols=cols,chunksize=100000):
                keep=part.start_time.str.startswith(months)
                if keep.any():chunks.append(part.loc[keep].copy())
    data = pd.concat(chunks, ignore_index=True)
    assert data.start_time.str.startswith('2019-08-').sum()==590184
    assert data.trip_id.is_unique and not data.isna().any().any()
    assert set(data.usertype)=={'Subscriber','Customer'}
    data['casual'] = data.usertype.eq('Customer').astype('int32')
    for col, short in [('start_time','s'),('end_time','e')]:
        dt = pd.to_datetime(data[col], format='%Y-%m-%d %H:%M:%S')
        data[short] = (dt-BASE).dt.total_seconds().astype('int32')
    data = data.rename(columns={'from_station_id':'o','to_station_id':'d'})
    assert (data.e>data.s).all() and data.s.between(0,END-1).all()
    return data.sort_values(['s','trip_id'],ignore_index=True)[['trip_id','s','e','o','d','casual']]

def boston():
    parts=[]
    cols=['starttime','stoptime','start station id','end station id','usertype']
    for name,sha in hashes.items():
        path=ROOT/name
        get_archive(path,URL+name,sha)
        with zipfile.ZipFile(path) as z,z.open(path.stem+'.csv') as stream:
            df=pd.read_csv(stream,usecols=cols)
        assert not df.isna().any().any() and set(df.usertype)=={'Customer','Subscriber'}
        assert df.starttime.str.startswith(name[:4]+'-'+name[4:6]+'-').all()
        parts.append(df)
    data=pd.concat(parts,ignore_index=True)
    assert data.starttime.is_monotonic_increasing
    data['trip_id']=np.arange(len(data))
    data['casual']=data.usertype.eq('Customer').astype('int32')
    for k,source in [('s','starttime'),('e','stoptime')]:
        ts=pd.to_datetime(data[source],format='%Y-%m-%d %H:%M:%S.%f').dt.floor('s')
        data[k]=((ts-BASE)//pd.Timedelta(seconds=1)).astype('int32')
    assert (data.e>data.s).all() and data.s.between(0,END-1).all()
    return data.rename(columns={'start station id':'o','end station id':'d'})[['trip_id','s','e','o','d','casual']]

params = dict(iterations=250,depth=6,learning_rate=0.08,l2_leaf_reg=5,
              loss_function='Logloss',random_seed=SEED,thread_count=THREADS,
              task_type='CPU',has_time=True,allow_writing_files=False,verbose=False)
def evaluate(p,target):
    return dict(brier=float(np.mean((p-target)**2)),log_loss=float(log_loss(target,p)),
                average_precision=float(average_precision_score(target,p)),
                roc_auc=float(roc_auc_score(target,p)),mean_prediction=float(p.mean()))



class Meter:
    def __enter__(self):
        self.start=time.perf_counter()
        self.proc=psutil.Process()
        self.rss0=self.peak=self.proc.memory_info().rss
        self.stop=threading.Event()
        def poll():
            while not self.stop.wait(.05):
                self.peak=max(self.peak,self.proc.memory_info().rss)
        self.thread=threading.Thread(target=poll,daemon=True)
        self.thread.start()
        return self
    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()
        self.stats=dict(seconds=time.perf_counter()-self.start,initial_RSS_MiB=self.rss0/2**20,
                        sampled_peak_RSS_MiB=max(self.peak,self.proc.memory_info().rss)/2**20)
def compare(probs,target,days,contrasts):
    scores={k:evaluate(p,target) for k,p in probs.items()}
    loss={k:(p-target)**2 for k,p in probs.items()}
    sizes = np.bincount(days,minlength=31)
    draws = np.random.default_rng(SEED).integers(0,len(sizes),size=(5000,len(sizes)))
    def paired(candidate,base):
        diff = loss[candidate]-loss[base]
        sums = np.bincount(days,weights=diff)
        sims = sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
        return dict(delta=float(diff.mean()),ci95=np.quantile(sims,[.025,.975]).tolist(),
                    relative_gain_pct=float(-100*diff.mean()/loss[base].mean()),
                    days_better=int((sums<0).sum()))



    comparison = {f'{a}_minus_{b}':paired(a,b) for a,b in contrasts}
    daily = pd.DataFrame({'october_day':np.arange(1,32),'n':sizes,
                          **{name:np.bincount(days,weights=values)/sizes for name,values in loss.items()}})
    for name in probs:
        assert np.isclose(np.average(daily[name],weights=sizes),scores[name]['brier'])
    for a,b in contrasts:
        check = comparison[f'{a}_minus_{b}']
        assert np.isclose(check['delta'],scores[a]['brier']-scores[b]['brier'])
        assert check['days_better']==int((daily[a]<daily[b]).sum())

    assert len(sizes)==31 and min(sizes)>0
    return dict(metrics=scores,comparisons=comparison,daily=daily.to_dict('records'))

def fit_city(city,H=180):
    old=original(city)
    stage='19'
    folder=OUT/f'{stage}_{city}_{H}'
    folder.mkdir(exist_ok=True)
    print(city,H,flush=True)
    start=time.perf_counter()
    trips=load(city)

    s, e, org, dest, casual = [trips[c].to_numpy(dtype='int32') for c in ['s','e','o','d','casual']]
    # Identifiers allocate array slots only. No frequency estimates use future data.
    K = int(max(org.max(),dest.max()))+1
    mark = 2*org + casual

    audit = dict(august_starts=int((s<TEST).sum()),september_starts=int(((s>=TEST)&(s<OCT)).sum()), october_starts=int((s>=OCT).sum()),
                 carried_in=int(((s<OCT)&(e>=OCT)).sum()),open_at_end=int((e>=END).sum()))
    def anchors_and_history():
        events = trips.loc[trips.e < END].sort_values(['d','e','trip_id'])
        events = events.assign(batch=events.groupby(['d','e']).trip_id.transform('size'))
        a = events.drop_duplicates(['d','e']).copy()
        a['idx'] = a.index
        a = a.sort_values('e',kind='stable',ignore_index=True)
        t = a.e.to_numpy()
        stop = np.where(t<REF,REF,END)
        a = a.loc[(t+H<stop)&((t<REF)|(t>=OCT))].reset_index(drop=True)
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

    reference=t<REF
    test=t>=OCT
    assert (reference|test).all()
    assert (t[reference]+H<REF).all() and (t[test]+H<END).all()
    assert not anchors.duplicated(['d','e']).any()
    assert np.array_equal(np.unique(t[test]//DAY),np.arange(61,92))
    y=np.full(len(t),-1,dtype='int8')
    print('October eligible anchors',int(test.sum()),flush=True)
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
        for day in range(OCT//DAY,END//DAY):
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
            if day in (61,68,75,82,91):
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
    print('October candidate presence',round(float((near[test]>0).mean()),4))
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
    y[test]=labels_for(OCT,END,test)
    for j in np.random.default_rng(SEED).choice(np.flatnonzero(test),100,replace=False):
        k=idx[j]; assert bool(y[j])==bool(((dest==dest[k])&(e>t[j])&(e<=t[j]+H)).any())
    audit['october_events']=int(test.sum());audit['october_positive']=int(y[test].sum())
    write(ROOT/f'features19_{city}.json',dict(audit=audit,delta=delta.tolist(),support=support.tolist(),base_seconds=base_time,group_seconds=group_time))
    np.savez(ROOT/(city+'_october_'+str(H)+'.npz'),s=s,e=e,org=org,dest=dest,triptype=casual,t=t,idx=idx,y=y,**dict(full))
if __name__=='__main__':
    for city in cities: fit_city(city)
