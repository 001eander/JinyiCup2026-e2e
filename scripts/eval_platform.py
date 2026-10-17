import sys, time
import numpy as np, pandas as pd, dai
sys.path.insert(0, '/home/aiuser/work/jinyi-cup')
from bigmodule import M

SD, ED = '2022-01-01 00:00:00', '2022-03-01 23:59:59'
lb = dai.query('SELECT date, instrument FROM cpt_jyc_2026_vwap', filters={'date': [SD, ED]}).df()
lb['date'] = pd.to_datetime(lb['date'])
lb = lb.drop_duplicates(['date', 'instrument'])
f = pd.read_csv('artifacts/factor_val_ens.csv')
f['date'] = pd.to_datetime(f['date'])
g = f.merge(lb, on=['date', 'instrument'], how='inner')
print('==== EVAL ensemble rows', len(g), 'sections', g['date'].nunique(), flush=True)
t0 = time.time()
try:
    M.jyc_eval._latest(factor_data=g[['date', 'instrument', 'factor']].copy(), show=True)
    print('==== OK %.1fs' % (time.time() - t0), flush=True)
except Exception as e:
    print('==== FAIL', repr(e), flush=True)
