import sys, subprocess, importlib.util
packages = {"numpy":"numpy>=1.24,<3", "pandas":"pandas>=2.0,<4",
            "sklearn":"scikit-learn>=1.3,<2", "catboost":"catboost==1.2.10"}
missing = [spec for mod, spec in packages.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])

from pathlib import Path
import hashlib, json, os, time, zipfile, tempfile, shutil, urllib.request, platform
import numpy as np
import pandas as pd
import sklearn, catboost
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from IPython.display import display

ROOT = Path.cwd()
OUT = ROOT / 'reports'
OUT.mkdir(exist_ok=True)
ARCHIVE = ROOT / 'Divvy_Trips_2019_Q3.zip'
URL = 'https://divvy-tripdata.s3.amazonaws.com/' + ARCHIVE.name
SHA = '5f4423f41ec7f4c004c55e05b9d510baaed25db63554c7df3da0879677f8f3da'
DAY, H, WINDOW = 86400, 180, 180
REF, VAL, TEST, END = 7*DAY, 21*DAY, 31*DAY, 61*DAY
BASE = pd.Timestamp('2019-08-01')
SEED = 42
THREADS = min(4, os.cpu_count() or 1)
versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, catboost=catboost.__version__)
print(versions, 'CPU threads', THREADS)
print(ROOT)

if importlib.util.find_spec('torch') is None:
    command = [sys.executable, '-m', 'pip', 'install', 'torch>=2.2']
    if sys.platform.startswith('linux') and platform.machine()=='x86_64':
        command.extend(['--index-url','https://download.pytorch.org/whl/cpu'])
    subprocess.check_call(command)

import torch
from torch import nn
from torch.nn import functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(THREADS)
versions.update(torch=str(torch.__version__),device=str(DEVICE),cuda=torch.version.cuda)
print('PyTorch', torch.__version__, DEVICE)

pilot_file = OUT / '01_divvy_pilot.json'
prior = json.loads(pilot_file.read_text(encoding='utf-8')) if pilot_file.is_file() else None
if prior is not None:
    assert prior['sha256']==SHA and prior['protocol']=='Divvy pilot 1.0'
    assert prior['horizon_seconds']==H and prior['departure_window_seconds']==WINDOW

from sklearn.preprocessing import StandardScaler
source02 = OUT / '02_divvy_tcn.json'
if not source02.is_file():
    raise FileNotFoundError(f'02 raporu gerekli. Beklenen yol {source02}')
previous = json.loads(source02.read_text(encoding='utf-8'))
assert previous['protocol']=='Divvy TCN development 1.0'
assert previous['sha256']==SHA and previous['seed']==SEED
assert previous['horizon_seconds']==H and previous['departure_window_seconds']==WINDOW
assert previous['periods']==dict(reference_and_tcn='2019-08-01/07',train='2019-08-08/21',validation='2019-08-22/31')
assert not previous['independent_test_used']
print('02 raporu okundu',previous['versions']['device'])

def read_prior(filename,protocol):
    path = OUT/filename
    if not path.is_file():
        raise FileNotFoundError(f'Önceki rapor eksik: {path}')
    record = json.loads(path.read_text(encoding='utf-8'))
    assert record['protocol']==protocol and record['sha256']==SHA
    assert record['horizon_seconds']==H and not record['independent_test_used']
    return record

if prior is None:
    raise FileNotFoundError(pilot_file)
assert prior['protocol']=='Divvy pilot 1.0' and not prior['independent_test_used']
mlp03 = read_prior('03_divvy_mlp.json','Divvy MLP development 1.0')
window04 = read_prior('04_divvy_window_robustness.json','Divvy departure window sensitivity 1.0')
assert window04['status']=='PASS'
assert window04['primary_window_seconds']==mlp03['departure_window_seconds']==WINDOW
assert previous['seed']==mlp03['seed']==window04['seed']==prior['trial_seed']==SEED
assert window04['window_seconds']==[30,60,120,180]
assert previous['periods']==mlp03['periods']
report_path = OUT/'05_divvy_temporal_test.json'
if report_path.exists():
    print('Aynı dönem için mevcut rapor var. Sonuçlar karşılaştırılacak ve ilk rapor korunacak.')
contrasts = [('B','A'),('M8','M7'),('MLP_B','MLP_A'),('M9','MLP_M7'),
             ('M8','B'),('M7','A'),('M9','MLP_B'),('MLP_M7','MLP_A'),
             ('M9','M8'),('MLP_B','B')]

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def get_archive():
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

def read_period():
    cols = ['trip_id','start_time','end_time','from_station_id','to_station_id','usertype']
    chunks = []
    with zipfile.ZipFile(ARCHIVE) as z, z.open(ARCHIVE.stem+'.csv') as f:
        for part in pd.read_csv(f, usecols=cols, chunksize=100000):
            keep = part.start_time.str.startswith(('2019-08-','2019-09-'))
            if keep.any():
                chunks.append(part.loc[keep].copy())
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

input_hashes = {p.name:digest(p) for p in (pilot_file,source02,OUT/'03_divvy_mlp.json',OUT/'04_divvy_window_robustness.json')}
assert input_hashes[source02.name]==mlp03['input02_sha256']
for filename,recorded in window04['input_report_hashes'].items():
    assert input_hashes[filename]==recorded,filename
get_archive()
trips = read_period()
s, e, org, dest, casual = [trips[c].to_numpy(dtype='int32') for c in ['s','e','o','d','casual']]
# Identifiers allocate array slots only. No frequency estimates use future data.
K = int(max(org.max(),dest.max()))+1
mark = 2*org + casual

assert (s<TEST).sum()==590184 and np.all(s[1:]>=s[:-1])
assert np.all(org>=0) and np.all(dest>=0)
audit = dict(august_starts=int((s<TEST).sum()),september_starts=int((s>=TEST).sum()),
             carried_in=int(((s<TEST)&(e>=TEST)).sum()),open_at_end=int((e>=END).sum()))
assert audit['carried_in']==prior['audit']['open_at_end']
print(audit)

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
    # Keep events in the last three minutes as possible outcomes.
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
    assert audit[name]==prior['audit'][name]==window04['audit'][name]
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
assert int((near[valid]>0).sum())==window04['coverage']['180']['n_events']
del row,other,anchor_id,gap,pair_type,gap_bin,pair_key,p_ind,p_cond,min_gap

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

assert [int(m.sum()) for m in (reference,train,valid)] == [140345,248285,182269]

assert list(A)==prior['baseline_features'] and list(group)==prior['added_features']
assert (y[test]==-1).all()

HISTORY = 60
def flow_sequences():
    edges = np.arange(-HISTORY,1,dtype='int32')*60
    sequences = np.empty((len(t),2,HISTORY),dtype='float32')
    stations = anchors.groupby('d').indices
    for channel,(locations,times,prefix) in enumerate([(dest,e,'in'),(org,s,'out')]):
        groups = pd.Series(locations).groupby(locations).indices
        for station,positions in stations.items():
            stream = np.sort(times[groups.get(station,np.empty(0,dtype=int))])
            bounds = t[positions,None]+edges
            counts = np.diff(stream.searchsorted(bounds,side='left'),axis=1)
            sequences[positions,channel,:] = counts
        for minutes in [3,5,15,30,60]:
            totals = sequences[:,channel,-minutes:].sum(axis=1)
            assert np.array_equal(totals,classic[f'{prefix}_{minutes}m'].to_numpy())
    np.log1p(sequences,out=sequences)
    return torch.from_numpy(sequences)

sequences = flow_sequences()
encoder_fit = np.flatnonzero(reference & (t>=HISTORY*60))
assert np.all(t[encoder_fit]+H<REF) and t[train].min()>=REF
print('Dizi boyutları',tuple(sequences.shape),'TCN eğitim satırı',len(encoder_fit))

EPOCHS, BATCH, LR, WIDTH, EMBED = 4, 512, 0.003, 16, 32
DILATIONS = [1,2,4,8,16]
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False

class ResidualConv(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.left = 2*dilation
        self.conv = nn.Conv1d(WIDTH,WIDTH,kernel_size=3,dilation=dilation)

    def forward(self,x):
        return F.relu(x+self.conv(F.pad(x,(self.left,0))))

class StationTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(nn.Conv1d(2,WIDTH,1),nn.ReLU(),
                                    *[ResidualConv(d) for d in DILATIONS])
        self.projection = nn.Linear(WIDTH,EMBED)
        self.head = nn.Linear(EMBED,1)

    def forward(self,x):
        last = self.blocks(x)[:,:,-1]
        z = F.silu(self.projection(last))
        return self.head(z).squeeze(1),z

def train_tcn():
    net = StationTCN().to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=0.0001)
    batches = torch.Generator().manual_seed(SEED)
    x_ref = sequences[encoder_fit].to(DEVICE)
    y_ref = torch.tensor(y[encoder_fit],dtype=torch.float32,device=DEVICE)
    record = []
    for epoch in range(EPOCHS):
        order = torch.randperm(len(encoder_fit),generator=batches).to(DEVICE)
        total = torch.zeros((),device=DEVICE)
        for indices in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits,_ = net(x_ref[indices])
            loss = F.binary_cross_entropy_with_logits(logits,y_ref[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            optimizer.step()
            total += loss.detach()*len(indices)
        record.append(float(total.item()/len(encoder_fit)))
        print(f'Epoch {epoch+1}/{EPOCHS} · BCE {record[-1]:.6f}',flush=True)
    assert np.isfinite(record).all()
    return net.eval().requires_grad_(False),record

@torch.inference_mode()
def encode(net):
    z = np.zeros((len(t),EMBED),dtype='float32')
    p = np.zeros(len(t),dtype='float64')
    start = int(train.argmax())
    for left in range(start,len(t),1024):
        right = min(left+1024,len(t))
        logits,vectors = net(sequences[left:right].to(DEVICE))
        z[left:right] = vectors.cpu().numpy()
        p[left:right] = logits.sigmoid().cpu().numpy()
    assert np.isfinite(z).all() and np.isfinite(p).all()
    return pd.DataFrame(z,columns=[f'tcn_{i:02d}' for i in range(EMBED)]),p[evaluation]

encoder,history = train_tcn()
latent,tcn_prediction = encode(encoder)
print('Temsil boyutu',latent.loc[~reference].shape)
del sequences

params = dict(iterations=250,depth=6,learning_rate=0.08,l2_leaf_reg=5,
              loss_function='Logloss',random_seed=SEED,thread_count=THREADS,
              task_type='CPU',has_time=True,allow_writing_files=False,verbose=100)
def predict(x):
    model = CatBoostClassifier(**params)
    model.fit(x.loc[train],y[train],cat_features=['o','d'])
    return model.predict_proba(x.loc[evaluation])[:,1]

def evaluate(p,target):
    return dict(brier=float(np.mean((p-target)**2)),log_loss=float(log_loss(target,p)),
                average_precision=float(average_precision_score(target,p)),
                roc_auc=float(roc_auc_score(target,p)),mean_prediction=float(p.mean()))


features = {'M3':[classic],'A':[A],'B':[A,group],'M6':[classic,latent],
            'M7':[A,latent],'M8':[A,group,latent]}

assert all(audit[k]==previous['audit'][k] for k in ['reference','train','validation'])
assert len(encoder_fit)==previous['encoder']['fit_rows']
assert np.isfinite(history).all()
for model_name,frames in features.items():
    assert [c for frame in frames for c in frame]==previous['features'][model_name]
for key,value in params.items():
    if key not in ('thread_count','verbose'):
        assert previous['catboost'][key]==value


probabilities = {'M4':tcn_prediction}
for name,parts in features.items():
    print('CatBoost',name,flush=True)
    probabilities[name] = predict(pd.concat(parts,axis=1))

frame = pd.concat(features['M8'],axis=1)
assert frame.columns.is_unique
numeric_cols = frame.columns.drop(['o','d']).tolist()
scaler = StandardScaler().fit(frame.loc[train,numeric_cols])
station_maps = {col:pd.Index(frame.loc[train,col].unique()) for col in ['o','d']}

def make_inputs(mask):
    numeric = scaler.transform(frame.loc[mask,numeric_cols]).astype(np.float32)
    assert np.isfinite(numeric).all()
    ids = np.column_stack([codes.get_indexer(frame.loc[mask,col])+1
                           for col,codes in station_maps.items()])
    return (torch.as_tensor(numeric,device=DEVICE),
            torch.as_tensor(ids,dtype=torch.long,device=DEVICE))

x_train,station_train = make_inputs(train)
x_eval,station_eval = make_inputs(evaluation)
labels = torch.as_tensor(y[train],dtype=torch.float32,device=DEVICE)
assert station_train.min().item()>=1
model_inputs = {'MLP_A':'A','MLP_B':'B','MLP_M7':'M7','M9':'M8'}
masks = {}
for name,source in model_inputs.items():
    available = previous['features'][source]
    keep = [col in available for col in numeric_cols]
    assert sum(keep)+2==len(available)
    masks[name] = torch.tensor(keep,dtype=torch.float32,device=DEVICE)
    print(name, 'etkin özellik sayısı',sum(keep)+2)
unknown_counts = (station_eval[n_valid:]==0).sum(dim=0).cpu().tolist()
print('Testte eğitimde görülmeyen çıkış ve varış istasyonlarına ait satırlar',unknown_counts)
del frame

MLP_EPOCHS = 12
MLP_BATCH = 512
MLP_LR = 0.001
MLP_DECAY = 0.0001

class ReturnMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.numeric = nn.Linear(len(numeric_cols),64)
        self.origin = nn.Embedding(len(station_maps['o'])+1,64,padding_idx=0)
        self.destination = nn.Embedding(len(station_maps['d'])+1,64,padding_idx=0)
        for table in (self.origin,self.destination):
            nn.init.normal_(table.weight,std=0.02)
            with torch.no_grad():
                table.weight[0].zero_()
        self.output = nn.Sequential(nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self,x,station):
        h = self.numeric(x)+self.origin(station[:,0])+self.destination(station[:,1])
        return self.output(h).squeeze(1)

def fit_mlp(keep):
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    net = ReturnMLP().to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(),lr=MLP_LR,weight_decay=MLP_DECAY)
    x = x_train*keep
    training_curve = []
    for epoch in range(MLP_EPOCHS):
        net.train()
        order = torch.randperm(len(labels),generator=generator).to(DEVICE)
        total = torch.zeros((),device=DEVICE)
        for rows in order.split(MLP_BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = net(x[rows],station_train[rows])
            objective = F.binary_cross_entropy_with_logits(logits,labels[rows])
            objective.backward()
            optimizer.step()
            total += objective.detach()*len(rows)
        training_curve.append(total.item()/len(labels))
        if (epoch+1)%4==0:
            print(f'Epoch {epoch+1:02d} · BCE {training_curve[-1]:.6f}',flush=True)
    net.eval()
    with torch.inference_mode():
        chunks = []
        for start in range(0,len(x_eval),4096):
            rows = slice(start,start+4096)
            chunks.append(net(x_eval[rows]*keep,station_eval[rows]).sigmoid())
        p = torch.cat(chunks).cpu().numpy().astype(float)
    assert p.shape==(len(x_eval),) and np.isfinite(p).all() and np.isfinite(training_curve).all()
    return p,training_curve

curves = {}
for name,keep in masks.items():
    print(name,flush=True)
    probabilities[name],curves[name] = fit_mlp(keep)

del x_train,x_eval,station_train,station_eval
assert (y[test]==-1).all()
assert all(p.shape==(evaluation.sum(),) and np.isfinite(p).all() and
           (p>=0).all() and (p<=1).all() for p in probabilities.values())

august_scores = {name:evaluate(p[:n_valid],y[valid]) for name,p in probabilities.items()}
historical = {**previous['metrics'],**mlp03['metrics']}
replay = {name:metrics['brier']-historical[name]['brier'] for name,metrics in august_scores.items()}
print('Ağustos Brier farkları')
display(pd.Series(replay).to_frame('delta').round(8))
for current,original in [('A','A'),('B','B180')]:
    diff = august_scores[current]['brier']-window04['metrics'][original]['brier']
    if abs(diff)>1e-7:
        raise RuntimeError(f'Ağustos {current} kontrolü başarısız. 04 farkı {diff:.9f}')
assert (y[test]==-1).all()
print('Ağustos kontrolü geçti.')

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
scores = {name:evaluate(p[n_valid:],target) for name,p in probabilities.items()}
days = (t[test]-TEST)//DAY
sizes = np.bincount(days,minlength=30)
assert (sizes>0).all()
loss = {name:(p[n_valid:]-target)**2 for name,p in probabilities.items()}
draws = np.random.default_rng(SEED).integers(0,len(sizes),size=(5000,len(sizes)))
def paired(candidate,base):
    diff = loss[candidate]-loss[base]
    sums = np.bincount(days,weights=diff)
    sims = sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    return dict(delta=float(diff.mean()),ci95=np.quantile(sims,[.025,.975]).tolist(),
                relative_gain_pct=float(-100*diff.mean()/loss[base].mean()),
                days_better=int((sums<0).sum()))



comparison = {f'{a}_minus_{b}':paired(a,b) for a,b in contrasts}
daily = pd.DataFrame({'september_day':np.arange(1,31),'n':sizes,
                      **{name:np.bincount(days,weights=values)/sizes for name,values in loss.items()}})
for name in probabilities:
    assert np.isclose(np.average(daily[name],weights=sizes),scores[name]['brier'])
for a,b in contrasts:
    check = comparison[f'{a}_minus_{b}']
    assert np.isclose(check['delta'],scores[a]['brier']-scores[b]['brier'])
    assert check['days_better']==int((daily[a]<daily[b]).sum())
table = pd.DataFrame.from_dict(comparison,orient='index')
table[['low','high']] = np.array(table.pop('ci95').tolist())

assert len(sizes)==30 and sizes.sum()==len(target)
print('Birincil karşılaştırma · B − A')
print(comparison['B_minus_A'])
display(pd.DataFrame(scores).T.round(6))
display(table.round(6))

report = dict(
    protocol='Divvy temporal test 1.0',source=URL,sha256=SHA,input_hashes=input_hashes,
    versions=versions,seed=SEED,periods={**previous['periods'],'test':'2019-09-01/30'},
    audit=audit,independent_test_used=True,test_scope='Chicago temporal holdout',
    primary='B_minus_A',metric='brier',horizon_seconds=H,departure_window_seconds=WINDOW,
    individual_age_minutes=AGES,prior_weight=PRIOR,pair_shrinkage=50,
    encoder={**previous['encoder'],'training_bce':history},catboost=params,
    mlp={**mlp03['mlp'],'training_bce':curves,'unseen_counts':unknown_counts},
    feature_sets={**previous['features'],**mlp03['features']},
    august_replay_brier_diff=replay,august_metrics=august_scores,
    day_bootstrap_draws=len(draws),metrics=scores,comparisons=comparison,
    daily=daily.to_dict('records'))
payload = json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=OUT,delete=False) as tmp:
    tmp.write(payload)
staged = Path(tmp.name)
try:
    try:
        os.link(staged,report_path)
        print('Test raporu kaydedildi',report_path.resolve())
    except FileExistsError:
        first_run = json.loads(report_path.read_text(encoding='utf-8'))
        if first_run==report:
            print('İlk raporla aynı sonuçlar',report_path.resolve())
        else:
            print('İlk rapor korundu. Bu koşu önceki rapordan farklı.',report_path.resolve())
finally:
    staged.unlink(missing_ok=True)
