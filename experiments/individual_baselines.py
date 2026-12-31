"""Exact ages, alternative partial pooling and strictly past weekly updates."""
from trigger_controls import *
from exact_age import features
def run13(city):
    z=read(city)
    F,E=features(z,city,H)
    np.savez(ROOT/('ages_'+city+'.npz'),fixed=F,expanded=E)
    return models13(city,z,F,E)
def models13(city,z,F,E):
    A=pd.DataFrame({k:z[k] for k in original(city)['feature_sets']['A']})
    real=pd.DataFrame({k:z[k] for k in ['near_active','min_gap','same_type','mean_gap']})
    choices=['Sec','Hier','LongSec','LongHier']
    def inputs():
        yield 'A',A
        for k,arr in zip(choices,[F[:,:3],F[:,3:],E[:,:3],E[:,3:]]):
            X=A.copy()
            for j,col in enumerate(['expected','max_p','p_any']): X[col]=arr[:,j].astype('float32')
            yield k,X
            yield k+'Trigger',pd.concat([X,real],axis=1)
    pairs=[(k+'Trigger',k) for k in choices]+[(k,'A') for k in choices]+[('LongSec','Sec'),('Hier','Sec')]
    return train_models(city,z,inputs(),13,pairs,dict(reference_days=[7,14,21],fixed_days=7,prior=20,age_seconds=7200,H=180,primary='LongSecTrigger_minus_LongSec',check_events=9))
if __name__=='__main__':
    for c in sys.argv[1:] or cities: run13(c)
