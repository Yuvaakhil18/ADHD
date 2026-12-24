"""Matched first-run development comparison on participants with measured motion."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from training.motion_pca import features, spectral
from evaluation.development_checks import ids, y, site, folds, dest, compute_metrics

subjects = pd.read_csv('data/subjects_real.csv').set_index('subject_id')
from pathlib import Path
sources = {'aal/KKI/KKI':3,'Peking_1':1,'Peking_2':1,'Peking_3':1,'NYU':5,'NeuroIMAGE':4}
motion = pd.concat([pd.read_csv(Path('data/raw') / (name+'_motion.csv'),skipinitialspace=True).assign(source_site=s) for name,s in sources.items()])
motion['subject_id'] = motion.File.str.extract(r'^rp_(\d+)_session_1_rest_1\.1D$')[0]
motion = motion.dropna(subset=['subject_id']).copy()
motion['subject_id'] = motion.subject_id.astype(int)
motion = motion.set_index('subject_id', verify_integrity=True)
covariates = subjects.loc[ids.astype(int), ['age','sex']].join(motion[['Max Motion (mm)','Max Rotation (degree)']]).apply(pd.to_numeric, errors='coerce').to_numpy()
eligible = np.isfinite(covariates).all(axis=1)
assert np.array_equal(motion.loc[ids[eligible].astype(int),'source_site'],site[eligible]) and np.all(covariates[eligible,0]>0)
assert json.load(open('results_nested_grouped/protocol.json'))['subject_order']==ids.tolist()
cov = np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)
rows = []
with threadpool_limits(limits=1):
    logs = spectral(cov,np.log)
    for k, fold in enumerate(folds):
        tr,te = [np.array(fold[key])[eligible[fold[key]]] for key in ('train','test')]
        assert set(ids[tr]).isdisjoint(ids[te])
        x,v = features(cov,logs,tr,te)
        scale = StandardScaler().fit(covariates[tr])
        a,b = scale.transform(covariates[tr]),scale.transform(covariates[te])
        # Fixed block penalties: C=1 for metadata, .0001 for connectivity.
        for name,train,test in [('metadata',a,b),('connectivity',.01*x,.01*v),('combined',np.column_stack([a,.01*x]),np.column_stack([b,.01*v]))]:
            model = LogisticRegression(C=1,solver='lbfgs',class_weight='balanced',max_iter=1000)
            model.fit(train,y[tr])
            for idx,p in zip(te,model.predict_proba(test)[:,1]):
                rows.append((name,k,ids[idx],y[idx],p,1-p,int(p>=.5)))
d = pd.DataFrame(rows,columns=['model','fold','subject_id','label','p_adhd','p_healthy_control','predicted_class'])
stats = []
for name,g in d.groupby('model'):
    assert g.subject_id.is_unique and len(g)==eligible.sum()
    for fold,h in [('all',g),('KKI',g[g.subject_id.isin(ids[site==3])]),*g.groupby('fold')]:
        stats.append(dict(model=name,fold=fold,n=len(h),**compute_metrics(h.label,h.p_adhd)))
r=pd.DataFrame(stats)
d.to_csv(dest/'multisite_motion_predictions.csv',index=False)
r.to_csv(dest/'multisite_motion_metrics.csv',index=False)
print(r[r.fold.isin(['all','KKI'])][['model','fold','n','accuracy','recall_sensitivity','specificity','roc_auc','tn','fp','fn','tp']].to_string(index=False))
