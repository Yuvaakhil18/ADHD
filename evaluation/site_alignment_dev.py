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
from graphs.graph_utils import upper_triangle
from sklearn.metrics import roc_auc_score
from scipy.stats import binomtest

shared = pd.read_csv(dest/'nested_threshold_predictions.csv',dtype={'subject_id':str}).set_index('subject_id')
assert np.array_equal(np.isin(ids,shared.index), eligible)
rows=[]
with threadpool_limits(limits=1):
    logs = spectral(cov,np.log)
    for k,fold in enumerate(folds):
        tr,te = [np.array(fold[key])[eligible[fold[key]]] for key in ('train','test')]
        assert set(ids[tr]).isdisjoint(ids[te])
        prior = shared.loc[ids[te]]
        assert (prior.fold==k).all() and np.array_equal(prior.label,y[te])
        train,test = features(cov,logs,tr,te)
        base = np.empty((len(ids),train.shape[1]))
        base[tr],base[te] = train,test
        standardized = np.zeros_like(base)
        aligned = np.zeros_like(base)
        for s in np.unique(site):
            fit = tr[site[tr]==s]
            group = np.flatnonzero((site==s)&eligible)
            standardized[group] = StandardScaler().fit(base[fit]).transform(base[group])
            whitening = spectral(-.5*logs[fit].mean(0),np.exp)
            aligned[group] = upper_triangle(spectral(whitening@cov[group]@whitening,np.log))
        aligned = StandardScaler().fit(aligned[tr]).transform(aligned)
        nuisance = covariates[:,[0,2,3]]
        design = np.column_stack([np.ones(len(ids)),StandardScaler().fit(nuisance[tr]).transform(nuisance)])
        beta = np.linalg.lstsq(design[tr],aligned[tr],rcond=None)[0]
        residual = aligned-design@beta
        residual[~eligible]=0
        residual = StandardScaler().fit(residual[tr]).transform(residual)
        for name,x in [('original',base),('site_scale',standardized),('aligned',aligned),('aligned_adjusted',residual)]:
            model=LogisticRegression(C=1,solver='lbfgs',class_weight='balanced',max_iter=1000)
            prob=model.fit(.01*x[tr],y[tr]).predict_proba(.01*x[te])[:,1]
            if name=='original':
                assert np.allclose(prob,prior.p_adhd,rtol=0,atol=1e-8)
            for i,p in zip(te,prob):
                rows.append((name,k,ids[i],site[i],y[i],p,prior.threshold.iloc[0]))
d=pd.DataFrame(rows,columns=['model','fold','subject_id','site','label','p_adhd','threshold'])
d['correct']=(d.p_adhd>=d.threshold)==d.label
d.to_csv(dest/'site_alignment_predictions.csv',index=False)
metrics=[]
for name,g in d.groupby('model',sort=False):
    assert len(g)==501 and g.subject_id.is_unique
    for scope,h in [('overall',g),('KKI',g[g.site==3]),*g.groupby('fold')]:
        pred=h.p_adhd>=h.threshold
        metrics.append([name,scope,len(h),h.correct.sum(),sum(pred&(h.label==1)),sum(pred&(h.label==0)),roc_auc_score(h.label,h.p_adhd)])
r=pd.DataFrame(metrics,columns=['model','scope','n','correct','tp','fp','auc'])
r.to_csv(dest/'site_alignment_metrics.csv',index=False)
print(r.iloc[[i for i in range(len(r)) if i%7<2]].round(3))
