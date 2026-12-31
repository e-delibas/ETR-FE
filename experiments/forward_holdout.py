"""Locked October test of original, frozen A and ETR-FE B3."""
import forward_features as b
import feature_engineering as old
from forward_features import *
def run(city):
    lock=ROOT/'LOCK.md'
    assert lock.exists()
    oldfile=ROOT/(city+'_180.npz')
    if not oldfile.exists():old.fit_city(city,180)
    with np.load(oldfile) as f:
        oldz=dict(f)
    cache=ROOT/(city+'_october_180.npz')
    if not cache.exists():b.fit_city(city,180)
    with np.load(cache) as f:z=dict(f)
    meta=json.loads((ROOT/f'features19_{city}.json').read_text())
    # Confirm that the original historical reference is unchanged after adding new month.
    ref=z['t']<REF;oldref=oldz['t']<REF
    assert np.array_equal(z['t'][ref],oldz['t'][oldref])
    assert np.array_equal(z['d'][ref],oldz['d'][oldref])
    for key in ('near_active','min_gap','same_type','mean_gap','candidate_individual','conditional_sum','excess'):
        assert np.allclose(z[key][ref],oldz[key][oldref],atol=1e-7,rtol=1e-7),key
    test=z['t']>=OCT;oldtest=oldz['t']>=TEST;train=(oldz['t']>=REF)&(oldz['t']<VAL)
    folder=ROOT/'frozen_models'/city;cfg=original(city);previous=json.loads((ROOT/'reference/replay.json').read_text())[city]
    pred={};model_info={}
    prior=folder/'result.json'
    has_prior=prior.exists()
    if has_prior:
        origresult=json.loads(prior.read_text())
        assert np.array_equal(meta['support'],origresult['pair_support'])
        assert np.allclose(meta['delta'],origresult['corrections'],atol=1e-10)
    for name,kind in [('A','A'),('B3','B')]:
        cols=cfg['feature_sets'][kind]
        X0=pd.DataFrame({k:oldz[k] for k in cols})
        X=pd.DataFrame({k:z[k][test] for k in cols})
        model=CatBoostClassifier(**params);path=folder/(name+'.cbm')
        if has_prior and path.exists():
            sha=digest(path);assert sha==origresult['artifacts'][name+'.cbm']
            model.load_model(str(path));source='verified original 07 model'
        else:
            model.fit(X0.loc[train],oldz['y'][train],cat_features=['o','d'])
            sha=None;source='rebuilt on original Aug 8–21 training set'
        assert cols==model.feature_names_
        sep=model.predict_proba(X0.loc[oldtest])[:,1];bs=float(np.mean((sep-oldz['y'][oldtest])**2))
        assert abs(bs-previous[name]['brier'])<1e-7,(city,name,bs)
        if has_prior and (folder/'events.npz').exists():
            fp=folder/'events.npz';assert digest(fp)==origresult['artifacts']['events.npz']
            with np.load(fp) as f:
                assert all(np.array_equal(f[k],oldz[k][oldtest]) for k in ['t','d','y'])
                assert np.allclose(sep,f[name],atol=1e-10,rtol=1e-10)
        pred[name]=model.predict_proba(X)[:,1]
        model_info[name]=dict(source=source,sha256=sha,original_sep_brier=bs,features=cols)
        del model,X,X0;gc.collect()
    r=compare(pred,z['y'][test],(z['t'][test]-OCT)//DAY,[('B3','A')])
    n=len(z['t'][test]);r.update(stage='19',city=city,H=180,W=180,period='2019-10-01/31',n=n,positive=int(z['y'][test].sum()),positive_rate=float(z['y'][test].mean()),models=model_info,feature_audit=meta,versions=versions,lock_sha256=digest(lock),source_hashes={p.name:digest(p) for p in ([ARCHIVE,Q4] if city=='Chicago' else [ROOT/k for k in hashes])},post_hoc=False,protocol='new forward October holdout; original August fitted models frozen; no September/October refit or tuning')
    write(ROOT/f'19_{city}.json',r)
    print(city,'October results',json.dumps(r['metrics']),r['comparisons'],flush=True)
if __name__=='__main__':
    for city in sys.argv[1:] or cities:run(city)
