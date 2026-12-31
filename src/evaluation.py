from feature_engineering import *
def read(city,H):
    path=ROOT/(city+'_'+str(H)+'.npz')
    if not path.exists(): fit_city(city,H)
    with np.load(path) as f: return dict(f)
def frame(z,city,kind='A'):
    return pd.DataFrame({k:z[k] for k in original(city)['feature_sets'][kind]})
def compact(z):
    return pd.DataFrame({k:z[k] for k in ('near_active','min_gap','same_type','mean_gap')})
class Exp:
    def __init__(self,z,city,stage,horizon=180):
        self.z=z; self.city=city; self.stage=stage; self.H=horizon
        self.train=(z['t']>=REF)&(z['t']<VAL); self.val=(z['t']>=VAL)&(z['t']<TEST); self.test=z['t']>=TEST
        self.pred={};self.vpred={};self.settings={}
    def fit(self,name,X,**kw):
        assert X.shape[0]==len(self.z['t']) and np.isfinite(X.values).all() and not X.columns.duplicated().any()
        settings={**params,**kw}
        m=CatBoostClassifier(**settings)
        print(self.city,name,X.shape,flush=True)
        m.fit(X.loc[self.train],self.z['y'][self.train],cat_features=['o','d'])
        self.vpred[name]=m.predict_proba(X.loc[self.val])[:,1]
        self.pred[name]=m.predict_proba(X.loc[self.test])[:,1]
        self.settings[name]=dict(params=settings,features=list(X))
        print(name,'val',self.brier(name,True),'test',self.brier(name),flush=True)
        del m;gc.collect()
    def brier(self,name,val=False):
        return float(np.mean(((self.vpred if val else self.pred)[name]-self.z['y'][self.val if val else self.test])**2))
    def finish(self,contrasts,**kw):
        z=self.z
        result=compare(self.pred,z['y'][self.test],(z['t'][self.test]-TEST)//DAY,contrasts)
        result.update(city=self.city,stage=self.stage,H=self.H,post_hoc=True,versions=versions,settings=self.settings,validation_brier={k:self.brier(k,True) for k in self.vpred},**kw)
        write(ROOT/f'{self.stage}_{self.city}.json',result)
        return result
