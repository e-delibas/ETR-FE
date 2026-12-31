from evaluation import *
def restore(exp):
    z,city=exp.z,exp.city;folder=ROOT/'events07'/city;fp=folder/'events.npz'
    old=json.loads((ROOT/'reference/replay.json').read_text())[city]
    if fp.exists() and (folder/'result.json').exists():
        assert digest(fp)==json.loads((folder/'result.json').read_text())['artifacts']['events.npz']
        with np.load(fp) as f:
            assert all(np.array_equal(f[k],z[k][exp.test]) for k in ['t','d','y'])
            for k in ['A','B3','C3']:
                if k in f:exp.pred[k]=f[k]
    for k in ['A','B3','C3']:
        if k not in exp.pred:
            X=frame(z,city,'B' if k=='B3' else 'A')
            if k=='C3':X=pd.concat([X,compact(z)],axis=1)
            exp.fit(k,X)
        else:exp.settings[k]={'source':'verified original 07 replay'}
        assert abs(exp.brier(k)-old[k]['brier'])<1e-7,(k,exp.brier(k),old[k]['brier'])
