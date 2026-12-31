"""Within-group paired losses for existing 07 predictions and the 12 indicator."""
from trigger_controls import *
def check(city):
    z=read(city)
    t=z['t']; tr=(t>=REF)&(t<VAL); te=t>=TEST
    days=(t[te]-TEST)//DAY
    X=pd.DataFrame({k:z[k] for k in original(city)['feature_sets']['A']})
    X['present']=(z['near_active']>0).astype(int)
    model=CatBoostClassifier(**params)
    model.fit(X.loc[tr],z['y'][tr],cat_features=['o','d'])
    indicator=model.predict_proba(X.loc[te])[:,1]
    folder=ROOT/'extensions'/('07_'+city+'_180')
    if not (folder/"events.npz").exists(): folder=ROOT/"extensions"/("12_"+city+"_180")
    path=folder/'events.npz'
    rec=json.loads((folder/'result.json').read_text())
    assert digest(path)==rec['artifacts']['events.npz']
    with np.load(path) as events:
        for k in ['d','t','y']:assert np.array_equal(events[k],z[k][te])
        assert np.array_equal(events['near'],z['near_active'][te])
        pred=dict(A=events['A'],Indicator=indicator,B3=events['B3'])
        y=events['y']
    results={}
    for label,b in [('absent',0),('present',1)]:
        m=(X.present.values[te]==b)
        results[label]=compare({k:v[m] for k,v in pred.items()},y[m],days[m],[('Indicator','A'),('B3','Indicator')])
        results[label]['n']=int(m.sum())
        print(city,label,results[label]['comparisons'])
    results['overall_indicator']=float(np.mean((indicator-y)**2))
    write(ROOT/f'subgroup_{city}.json',results)
if __name__=='__main__':
    for city in cities:check(city)
