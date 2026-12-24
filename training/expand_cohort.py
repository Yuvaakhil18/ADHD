"""Preserve every original test assignment. Add OHSU as a fifth site."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from training.run_probes import shrink
from training.paired_atlas import ids,z
from training.fc_probes import spectral,upper_triangle,check_no_leakage,output,summarize
from training.splits import make_outer_splits
from evaluation.metrics import compute_metrics

def run():
    root=Path('results_expansion')
    root.mkdir(exist_ok=True)
    table=pd.read_csv('data/subjects_real.csv',dtype={'subject_id':str})
    cohort=pd.read_csv('results_sensitivity/cohort.csv',dtype={'subject_id':str})
    extra=cohort[~cohort.subject_id.isin(ids)]
    d=table.set_index('subject_id').loc[list(ids)+extra.subject_id.tolist()]
    assert d.index.is_unique and d.included.all() and len(d)==574
    y=d.label.to_numpy(int); site=d.site.to_numpy(int); subjects=d.index.to_numpy(str)
    assert np.array_equal(y[:502],z['y']) and np.array_equal(site[:502],z['site'])
    assert set(site[502:])=={6} and np.array_equal(y[502:],extra.label)
    matrices=[]; lengths=[]
    for sid in subjects:
        ts=np.load(f'data/timeseries/{sid}.npy')
        assert ts.shape[1]==116 and len(ts)>=70 and np.isfinite(ts).all() and (ts.std(0)<1e-8).mean()<=.05
        lengths.append(len(ts));matrices.append(shrink(ts))
    assert min(lengths[:502])>=100 and max(lengths[502:])<100
    cov=np.stack(matrices).astype(float)
    assert np.allclose(cov[:502],np.load('results_nested_grouped/connectivity.npz')['shrinkage'],atol=1e-6)
    logs=spectral(cov,np.log)
    d[['label','site','quality']].assign(frames=lengths).to_csv(root/'cohort.csv')
    dataset=dict(y=y,subject_id=subjects,site=site)
    rows=[]
    for scheme,source in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/scheme
        dest.mkdir(exist_ok=True)
        orig=json.loads(Path(source,'splits.json').read_text())['outer']
        new=make_outer_splits(y[502:],site[502:],subjects[502:]) if scheme=='grouped' else []
        tests=[f['test']+([502+i for i in new[k]['test']] if new else []) for k,f in enumerate(orig)]
        if not new: tests.append(list(range(502,574)))
        folds=[dict(test=t,train=sorted(set(range(574))-set(t))) for t in tests]
        check_no_leakage(folds,subjects)
        (dest/'splits.json').write_text(json.dumps(dict(outer=folds)))
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            if not new: assert set(site[tr]).isdisjoint(site[te])
            w=spectral(-.5*logs[tr].mean(0),np.exp)
            x=upper_triangle(spectral(w@cov@w,np.log))
            x=StandardScaler().fit(x[tr]).transform(x)
            model=LogisticRegression(C=.0001,solver='liblinear',random_state=45+10*k,class_weight='balanced')
            p=model.fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
            output(dest,'expanded',k,dataset,te,p,dict(C=.0001,seed=45+10*k))
            for label,mask in [('all',te>=0),('original',te<502),('extra',te>=502)]:
                if not mask.any(): continue
                if label=='original': assert te[mask].tolist()==orig[k]['test']
                rows.append(dict(scheme=scheme,cohort=label,fold=k,n=mask.sum(),**compute_metrics(y[te[mask]],p[mask])))
        summarize(dest/'preds',dest/'tables')
    r=pd.DataFrame(rows)
    r.to_csv(root/'metrics.csv',index=False)
    print(r.groupby(['scheme','cohort'])[['accuracy','balanced_accuracy','roc_auc']].mean())
if __name__=='__main__':
    with threadpool_limits(limits=1): run()
