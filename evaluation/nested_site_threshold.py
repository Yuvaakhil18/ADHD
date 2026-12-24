"""Select one shared threshold per outer fold using inner out-of-fold probabilities."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from training.motion_pca import features, spectral
from evaluation.development_checks import ids, y, site, folds, dest

prior = pd.read_csv(dest/'multisite_motion_predictions.csv', dtype={'subject_id':str})
reference = prior.query("model=='connectivity'").set_index('subject_id',verify_integrity=True)
eligible = np.isin(ids,reference.index)
assert eligible.sum()==501 and json.load(open('results_nested_grouped/protocol.json'))['subject_order']==ids.tolist()
cov = np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)

def predict(train,test):
    assert set(ids[train]).isdisjoint(ids[test])
    x,v = features(cov,logs,train,test)
    model = LogisticRegression(C=1,solver='lbfgs',class_weight='balanced',max_iter=1000)
    return model.fit(.01*x,y[train]).predict_proba(.01*v)[:,1]

def select_site_threshold(scores, target):
    floor = np.mean((scores >= .5) == target) - .02
    candidates = []
    for threshold in np.arange(30, 51) / 100:
        decision = scores >= threshold
        accuracy = np.mean(decision == target)
        if accuracy >= floor:
            candidates.append((decision[target == 1].mean(), accuracy, threshold))
    return max(candidates)[2]

rows = []
with threadpool_limits(limits=1):
    logs = spectral(cov,np.log)
    for k,fold in enumerate(folds):
        train,test = [np.array(fold[key])[eligible[fold[key]]] for key in ('train','test')]
        inner = StratifiedGroupKFold(4,shuffle=True,random_state=42+k)
        scores = np.full(len(train),np.nan)
        for fit,val in inner.split(train,site[train]*10+y[train],ids[train]):
            scores[val] = predict(train[fit],train[val])
        assert np.isfinite(scores).all()
        target = y[train]
        floor = np.mean((scores>=.5)==target)-.02
        candidates = []
        for threshold in np.arange(30,51)/100:
            decision = scores>=threshold
            accuracy = np.mean(decision==target)
            if accuracy>=floor:
                candidates.append((decision[target==1].mean(),accuracy,threshold))
        threshold = max(candidates)[2]
        prob = predict(train,test)
        assert np.allclose(prob,reference.loc[ids[test],'p_adhd'])
        site_thresholds = {}
        for loc in np.unique(site[train]):
            mask = site[train] == loc
            assert len(np.unique(target[mask])) == 2
            site_thresholds[loc] = select_site_threshold(scores[mask], target[mask])
        selected = [site_thresholds[loc] for loc in site[test]]
        rows.extend(zip(ids[test],site[test],y[test],prob,[threshold]*len(test),selected,[k]*len(test)))
d = pd.DataFrame(rows,columns=['subject_id','site','label','p_adhd','threshold','site_threshold','fold'])
assert d.subject_id.is_unique and len(d)==501
prior_shared = pd.read_csv(dest/'nested_threshold_predictions.csv',dtype={'subject_id':str}).set_index('subject_id').loc[d.subject_id]
assert np.allclose(prior_shared.threshold,d.threshold) and np.allclose(prior_shared.p_adhd,d.p_adhd)
d.to_csv(dest/'nested_site_threshold_predictions.csv',index=False)
print(d.groupby(['fold','site']).site_threshold.first().unstack())
print(d.groupby('fold').threshold.first())
for group in [d,d[d.site==3]]:
    for threshold in [group.threshold,group.site_threshold]:
        pred = group.p_adhd>=threshold
        print(len(group),'correct',sum(pred==group.label),'TP',sum(pred & (group.label==1)),'FP',sum(pred & (group.label==0)))
