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

shared=pd.read_csv(dest/'nested_threshold_predictions.csv',dtype={'subject_id':str}).set_index('subject_id')
weights=[i/100 for i in range(100,151,5)]
def probabilities(train,test,choices):
    assert set(ids[train]).isdisjoint(ids[test])
    x,v=features(cov,logs,train,test)
    base=len(train)/(2*np.bincount(y[train])[y[train]])
    out=[]
    for weight in choices:
        sample=base*np.where((site[train]==3)&(y[train]==1),weight,1.)
        model=LogisticRegression(C=1,solver='lbfgs',max_iter=1000)
        model.fit(.01*x,y[train],sample_weight=sample)
        out.append(model.predict_proba(.01*v)[:,1])
    return np.array(out)
grid=pd.read_csv(dest/'kki_fp_capped_weight_selection.csv')
rows=[]
choices=[]
with threadpool_limits(limits=1):
    logs=spectral(cov,np.log)
    for k,fold in enumerate(folds):
        train,test=[np.array(fold[key])[eligible[fold[key]]] for key in ('train','test')]
        candidates=grid[grid.fold==k]
        baseline=candidates[candidates.weight==1].iloc[0]
        selected=[]
        for allowance in [11,12]:
            valid=candidates[(candidates.accuracy>=baseline.accuracy-.02)&(candidates.kki_false_positives<=baseline.kki_false_positives+allowance)]
            best=valid.sort_values(['kki_recall','accuracy','weight'],ascending=[False,False,True]).iloc[0]
            selected.append(best.weight)
            choices.append((k,allowance,best.weight))
        probs=probabilities(train,test,[1.,*selected])
        assert np.allclose(probs[0],shared.loc[ids[test],'p_adhd'],atol=1e-8,rtol=0)
        rows.extend(zip(ids[test],site[test],y[test],[k]*len(test),shared.loc[ids[test],'threshold'],*probs))
d=pd.DataFrame(rows,columns=['subject_id','site','label','fold','threshold','original','plus_eleven','plus_twelve'])
assert len(d)==501 and d.subject_id.is_unique
d.to_csv(dest/'kki_fp_allowance_11_12_predictions.csv',index=False)
selection=pd.DataFrame(choices,columns=['fold','allowance','weight'])
selection.to_csv(dest/'kki_fp_allowance_11_12_selection.csv',index=False)
print(selection.pivot(index='fold',columns='allowance',values='weight'))
for g in [d,d[d.site==3]]:
    for col in ['original','plus_eleven','plus_twelve']:
        pred=g[col]>=g.threshold
        print(len(g),col,'correct',sum(pred==g.label),'TP',sum(pred&(g.label==1)),'FP',sum(pred&(g.label==0)))
