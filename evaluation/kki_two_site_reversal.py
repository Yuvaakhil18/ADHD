"""Fixed development experiment. Reuse the training-selected shared thresholds."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from evaluation.development_checks import ids,site,y,folds,dest
from training.motion_pca import spectral,features
from pathlib import Path

scores=pd.read_csv(dest/'nested_threshold_predictions.csv',dtype={'subject_id':str}).set_index('subject_id',verify_integrity=True)
eligible=np.isin(ids,scores.index)
assert json.load(open('results_nested_grouped/protocol.json'))['subject_order']==ids.tolist()
cov=np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)
rows=[]
headers=json.load(open(dest/'atlas_order.json'))
r,c=np.triu_indices(len(headers),1)
flags=pd.DataFrame({'region_a':np.array(headers)[r],'region_b':np.array(headers)[c]})
with threadpool_limits(limits=1):
    logs=spectral(cov,np.log)
    for k,f in enumerate(folds):
        tr,te=[np.array(f[key])[eligible[f[key]]] for key in ['train','test']]
        assert set(ids[tr]).isdisjoint(ids[te])
        x,v=features(cov,logs,tr,te)
        # Use within-site pooled SD as fixed scale for leave-one-out mean contrasts.
        positive, negative = [], []
        for loc in np.unique(site[tr]):
            case = x[(site[tr]==loc)&(y[tr]==1)]
            control = x[(site[tr]==loc)&(y[tr]==0)]
            nc, nh = len(case), len(control)
            sd = np.sqrt(((nc-1)*case.var(0,ddof=1)+(nh-1)*control.var(0,ddof=1))/(nc+nh-2))
            cm, hm = case.mean(0), control.mean(0)
            diff = cm-hm
            lower = diff + np.minimum((cm-case.max(0))/(nc-1),(control.min(0)-hm)/(nh-1))
            upper = diff + np.maximum((cm-case.min(0))/(nc-1),(control.max(0)-hm)/(nh-1))
            positive.append((sd>0)&(lower>=.30*sd))
            negative.append((sd>0)&(upper<=-.30*sd))
        locations = np.unique(site[tr])
        assert set(locations) == {1,3,4,5}
        kki = list(locations).index(3)
        other = locations != 3
        reverse = ((positive[kki] & (np.sum(np.asarray(negative)[other], axis=0) >= 2)) |
                   (negative[kki] & (np.sum(np.asarray(positive)[other], axis=0) >= 2)))
        flags[f'fold{k}']=reverse
        prior=scores.loc[ids[te]]
        assert (prior.fold==k).all() and prior.threshold.nunique()==1
        for name,factor in [('original',1.),('downweighted',.5)]:
            weight=.01*np.where(reverse,factor,1.)
            model=LogisticRegression(C=1,solver='lbfgs',class_weight='balanced',max_iter=1000).fit(x*weight,y[tr])
            prob=model.predict_proba(v*weight)[:,1]
            if name=='original': assert np.allclose(prob,prior.p_adhd,atol=1e-9,rtol=0)
            for idx,p in zip(te,prob):
                rows.append((name,k,ids[idx],site[idx],y[idx],p,prior.threshold.iloc[0]))
print(flags.iloc[:,2:].sum())
flags.to_csv(dest/'kki_two_site_reversal_flags.csv',index=False)
d=pd.DataFrame(rows,columns=['model','fold','subject_id','site','label','p_adhd','threshold'])
d['predicted']=d.p_adhd>=d.threshold
d.to_csv(dest/'kki_two_site_reversal_predictions.csv',index=False)
for name,g in d.groupby('model'):
    assert g.subject_id.is_unique and len(g)==501
    for h in [g,g[g.site==3]]:
        print(name,len(h),'correct',sum(h.predicted==h.label),'TP',sum(h.predicted&(h.label==1)),'FP',sum(h.predicted&(h.label==0)))
