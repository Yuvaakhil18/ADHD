"""Independent PLV feature probe. Development cohort only, no official test signals."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import hilbert
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from training.paired_atlas import ids,z
from training.fc_probes import check_no_leakage,upper_triangle,output,summarize
from training.atlas_fusion import aligned
import pandas as pd

def run():
    root=Path('results_plv_dev')
    assert set(ids.astype(int)).isdisjoint(pd.read_csv('data/raw/official_test_dx.csv',usecols=['ID']).ID)
    plv=[]
    for s in ids:
        x=np.load(f'data/timeseries/{s}.npy').astype(float)
        unit=np.exp(1j*np.angle(hilbert(x-x.mean(0),axis=0)))
        plv.append(abs(unit.conj().T@unit)/len(x))
    raw=upper_triangle(np.stack(plv))
    assert np.isfinite(raw).all() and raw.max()<=1.000001
    for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/scheme
        dest.mkdir(parents=True,exist_ok=True)
        ref=Path('results_atlas_exploratory')/scheme
        split=Path(folder,'splits.json').read_text()
        assert json.loads(split)==json.loads((ref/'splits.json').read_text())
        (dest/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            if scheme=='loso': assert set(z['site'][tr]).isdisjoint(z['site'][te])
            a=np.load(ref/f'aal{k}.npy').astype(float)
            b=StandardScaler().fit(raw[tr]).transform(raw)
            for name,x in [('control',a),('plv',b),('fusion',np.column_stack([a,b])/np.sqrt(2))]:
                clf=LogisticRegression(C=.0001,solver='liblinear',class_weight='balanced',random_state=45+10*k)
                p=clf.fit(x[tr],z['y'][tr]).predict_proba(x[te])[:,1]
                if name=='control':
                    old=aligned(Path('results_fc_probes/tangent')/scheme/'preds/tangent'/f'fold{k}.csv',te)
                    assert np.allclose(old,p,atol=1e-6)
                output(dest,name,k,z,te,p,dict(C=.0001,seed=45+10*k,threshold=.5))
                aligned(dest/'preds'/name/f'fold{k}.csv',te)
        print(scheme,summarize(dest/'preds',dest/'tables')[['experiment','accuracy','balanced_accuracy','roc_auc']].to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1): run()
