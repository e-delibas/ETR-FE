from pathlib import Path
import sys,importlib.util,subprocess
assert sys.version_info >= (3,11) and __debug__
assert Path('hybrid.py').is_file(), 'ZIP klasörünü açıp notebook ile aynı dizinde çalışın.'
specs={'numpy':'numpy>=1.24,<3','pandas':'pandas>=2,<4','scipy':'scipy>=1.10','sklearn':'scikit-learn>=1.3,<2','catboost':'catboost==1.2.10','psutil':'psutil>=5.9'}
missing=[v for k,v in specs.items() if importlib.util.find_spec(k) is None]
if missing: subprocess.check_call([sys.executable,'-m','pip','install',*missing])
import hybrid as h
import pandas as pd
from IPython.display import display
assert h.ROOT==Path.cwd().resolve()
assert h.catboost.__version__=='1.2.10', 'CatBoost 1.2.10 kullanın ve çekirdeği yeniden başlatın.'
for city in h.cities: h.original(city)
print(h.versions,h.OUT)
results={}
h.require('07_ablation')

city='Chicago'
r=results[city]=h.processes(city)
display(pd.DataFrame(r['metrics']).T)
display(pd.DataFrame(r['comparisons']).T)

city='Boston'
r=results[city]=h.processes(city)
display(pd.DataFrame(r['metrics']).T)
display(pd.DataFrame(r['comparisons']).T)

for city,r in results.items(): print(city,r['selected'])
report=h.save_report('08_event_baselines',results)
