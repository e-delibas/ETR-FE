from evaluation import *
from exact_age import features
def run(city):
    H=60;z=read(city,H)
    e=Exp(z,city,'13B',H)
    A=frame(z,city)
    C=compact(z)
    e.fit('A',A)
    e.fit('B3',frame(z,city,'B'))
    replay=json.loads((ROOT/'reference/09_horizons.json').read_text())['results'][city]['60']
    for k in ['A','B3']:
        assert abs(e.brier(k)-replay['metrics'][k]['brier'])<1e-7,(city,k)
    F,E=features(z,city,H)
    np.savez(ROOT/f'exact60_{city}.npz',fixed=F,expanded=E)
    e.fit('C3',pd.concat([A,C],axis=1))
    for k,arr in [('Sec',F[:,:3]),('LongSec',E[:,:3])]:
        X=A.copy()
        for j,c in enumerate(['expected','max_p','p_any']): X[c]=arr[:,j].astype('float32')
        e.fit(k,X)
        e.fit(k+'Trigger',pd.concat([X,C],axis=1))
    e.finish([('B3','A'),('C3','A'),('Sec','A'),('LongSec','A'),('SecTrigger','Sec'),('LongSecTrigger','LongSec')],reference_days=[7,14,21],replay='09 horizons, 60 seconds',exact_age_checks=9)
if __name__=='__main__':
    for city in sys.argv[1:] or cities:run(city)
