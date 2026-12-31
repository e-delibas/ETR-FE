"""Permutation invariant set models, fixed split and validation-only checkpoint selection."""
from evaluation import *
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
BATCH=1024
EPOCHS=12
def pools(z):
    s,e,o,t,i=[z[k] for k in ('s','e','org','t','idx')]
    stride=int(s.max())+10000;order=np.lexsort((s,o));key=o[order].astype('int64')*stride+s[order];center=o[i].astype('int64')*stride+s[i]
    low=np.maximum(0,np.minimum(t-7199,s[i]-180))
    high=t
    lo=key.searchsorted(o[i].astype('int64')*stride+low)
    hi=key.searchsorted(o[i].astype('int64')*stride+high,side='right')
    ptr=[np.zeros(len(t)+1,dtype=np.int64) for _ in range(2)];alljs=[[],[]]
    for start in range(0,len(t),20000):
        stop=min(start+20000,len(t));L=lo[start:stop];w=hi[start:stop]-L
        r=np.repeat(np.arange(start,stop),w)
        j=order[np.arange(len(r))+np.repeat(L-(np.cumsum(w)-w),w)]
        active=e[j]>t[r];r,j=r[active],j[active]
        near=np.abs(s[j]-s[i[r]])<=180
        for k,mask in enumerate([near,near|(t[r]-s[j]<7200)]):
            cnt=np.bincount(r[mask]-start,minlength=stop-start)
            ptr[k][start+1:stop+1]=ptr[k][start]+np.cumsum(cnt)
            alljs[k].append(j[mask].astype('int32'))
    result=[(p,np.concatenate(a)) for p,a in zip(ptr,alljs)]
    assert np.array_equal(np.diff(ptr[0]),z['near_active'])
    for r in np.random.default_rng(42).choice(len(t),20,replace=False):
        active=(s<=t[r])&(e>t[r])&(o==o[i[r]])
        near=np.abs(s-s[i[r]])<=180
        for (p,j),m in zip(result,[near,near|(t[r]-s<7200)]):
            assert np.array_equal(np.sort(j[p[r]:p[r+1]]),np.flatnonzero(active&m))
    return result
class Model(nn.Module):
    def __init__(self,n,dims,sets):
        super().__init__();self.emb=nn.Embedding(n,12);self.sets=sets
        if sets:self.phi=nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,24),nn.ReLU())
        self.net=nn.Sequential(nn.Linear(dims+24+(49 if sets else 0),64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x,c,items=None,r=None):
        h=[x,self.emb(c).flatten(1)]
        if self.sets:
            v=self.phi(items);a=v.new_zeros((len(x),24)).index_add(0,r,v)
            n=v.new_zeros((len(x),1)).index_add(0,r,v.new_ones((len(v),1)))
            # Sum pooling is permutation-invariant; include mean and count to ease learning.
            h.extend([torch.log1p(a),a/n.clamp(min=1),torch.log1p(n)])
        return self.net(torch.cat(h,dim=1)).squeeze(1)
def run(city):
    z=read(city,180);ex=Exp(z,city,'17');s,t,i,u=[z[k] for k in ('s','t','idx','triptype')];y=z['y'].astype('float32')
    # Existing scores reused only on identical test events; no retraining of old CatBoost needed.
    fpath=ROOT/'events07'/city/'events.npz'
    if fpath.exists():
        assert digest(fpath)==json.loads((fpath.parent/'result.json').read_text())['artifacts']['events.npz']
        with np.load(fpath) as f:
            assert all(np.array_equal(f[k],z[k][ex.test]) for k in ['t','d','y'])
            for name in ['A','B3']:ex.pred['CatBoost_'+name]=f[name];ex.settings['CatBoost_'+name]={'source':'verified 07 replay'}
    else:
        ex.fit('CatBoost_A',frame(z,city));ex.fit('CatBoost_B3',frame(z,city,'B'))
    a=frame(z,city).drop(columns=['o','d']);c3=pd.concat([a,compact(z)],axis=1)
    train,val,test=[np.flatnonzero(k) for k in (ex.train,ex.val,ex.test)]
    loc=np.stack([z['o'],z['d']],axis=1);known=np.unique(loc[train])
    cat=np.searchsorted(known,loc);valid=(cat<len(known))&(known[np.minimum(cat,len(known)-1)]==loc)
    cat=np.where(valid,cat+1,0).astype('int64')
    a,c3=[StandardScaler().fit(x.iloc[train]).transform(x).astype('float32') for x in (a,c3)]
    sets=pools(z)
    print(city,'sets',[(len(j),int(np.diff(p).max()),float(np.diff(p).mean())) for p,j in sets],flush=True)
    def batch(idx,kind,pool):
        x=torch.from_numpy(kind[idx]);c=torch.from_numpy(cat[idx])
        if pool is None:return (x,c)
        p,j=pool;w=p[idx+1]-p[idx];r=np.repeat(np.arange(len(idx)),w)
        js=j[np.arange(len(r))+np.repeat(p[idx]-(np.cumsum(w)-w),w)]
        event=idx[r];gap=s[js]-s[i[event]];age=t[event]-s[js]
        v=np.stack([np.sign(gap)*np.log1p(np.abs(gap)/180),np.log1p(np.abs(gap)/180),np.log1p(age/180),u[js],u[js]==u[i[event]],np.abs(gap)<=180],axis=1).astype('float32')
        return x,c,torch.from_numpy(v),torch.from_numpy(r)
    for name,X,pool in [('MLP_A',a,None),('MLP_C3',c3,None),('DeepSets_Candidates',a,sets[0]),('DeepSets_Origin',a,sets[1])]:
        print(city,name,flush=True);torch.manual_seed(42)
        m=Model(len(known)+1,X.shape[1],pool is not None)
        # Ensure unknown station embedding is deterministic zero.
        with torch.no_grad():m.emb.weight[0].zero_()
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
        loss=nn.BCEWithLogitsLoss()
        def predict(idx):
            m.eval();p=[]
            with torch.no_grad():
                for j in range(0,len(idx),BATCH):p.append(m(*batch(idx[j:j+BATCH],X,pool)).sigmoid().numpy())
            return np.concatenate(p).astype('float64')
        best=np.inf;beststate=None;vals=[];rng=np.random.default_rng(42)
        for ep in range(EPOCHS):
            m.train()
            order=rng.permutation(train)
            for j in range(0,len(train),BATCH):
                idx=order[j:j+BATCH];opt.zero_grad(set_to_none=True);L=loss(m(*batch(idx,X,pool)),torch.from_numpy(y[idx]));L.backward();opt.step()
            p=predict(val);b=float(np.mean((p-y[val])**2));vals.append(b)
            if b<best:
                best=b;beststate={k:v.detach().clone() for k,v in m.state_dict().items()};epoch=ep+1
            print(city,name,ep+1,round(b,7),flush=True)
        m.load_state_dict(beststate);ex.vpred[name]=predict(val);ex.pred[name]=predict(test)
        ex.settings[name]=dict(seed=42,epochs=EPOCHS,selected_epoch=epoch,batch=BATCH,optimizer='AdamW lr=.001 wd=.0001',validation_curve=vals,parameters=sum(p.numel() for p in m.parameters()),set_items=['signed_log_gap','absolute_log_gap','log_age','user_type','same_type','within_180s'] if pool is not None else [],set_pool='log1p(sum(phi)), mean(phi), log1p(n)' if pool is not None else None)
        print(name,'test',ex.brier(name),flush=True)
    ex.finish([(a,b) for a,b in [('MLP_C3','MLP_A'),('DeepSets_Candidates','MLP_A'),('DeepSets_Origin','MLP_A'),('DeepSets_Candidates','MLP_C3'),('DeepSets_Origin','MLP_C3'),('DeepSets_Origin','DeepSets_Candidates'),('DeepSets_Origin','CatBoost_B3'),('DeepSets_Candidates','CatBoost_B3')]],torch=torch.__version__,set_audits=20,configuration='same context and anchor embeddings, 12 epochs, validation-only selection, same fixed H=180 and W=180',sets={k:dict(items=len(j),max_count=int(np.diff(p).max()),mean_count=float(np.diff(p).mean())) for k,(p,j) in zip(['candidate','same_origin'],sets)})
if __name__=='__main__':
    for city in sys.argv[1:] or cities:run(city)
