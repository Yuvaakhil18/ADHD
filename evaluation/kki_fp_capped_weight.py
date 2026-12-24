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
rows=[]
search=[]
with threadpool_limits(limits=1):
    logs=spectral(cov,np.log)
    for k,fold in enumerate(folds):
        train,test=[np.array(fold[key])[eligible[fold[key]]] for key in ('train','test')]
        threshold=shared.loc[ids[test],'threshold'].unique().item()
        inner=StratifiedGroupKFold(4,shuffle=True,random_state=42+k)
        scores=np.full((len(weights),len(train)),np.nan)
        for fit,val in inner.split(train,site[train]*10+y[train],ids[train]):
            scores[:,val]=probabilities(train[fit],train[val],weights)
        assert np.isfinite(scores).all()
        decisions=scores>=threshold
        accuracy=(decisions==y[train]).mean(1)
        recall=decisions[:,(site[train]==3)&(y[train]==1)].mean(1)
        false_positives=decisions[:,(site[train]==3)&(y[train]==0)].sum(1)
        best=max((recall[i],accuracy[i],-i) for i in range(len(weights)) if accuracy[i]>=accuracy[0]-.02 and false_positives[i]<=false_positives[0])
        chosen=weights[-best[2]]
        search.extend((k,w,a,r,fp,chosen) for w,a,r,fp in zip(weights,accuracy,recall,false_positives))
        original,weighted=probabilities(train,test,[1.,chosen])
        assert np.allclose(original,shared.loc[ids[test],'p_adhd'],rtol=0,atol=1e-8)
        rows.extend(zip(ids[test],site[test],y[test],[k]*len(test),[threshold]*len(test),original,weighted))
d=pd.DataFrame(rows,columns=['id','site','label','fold','threshold','original','weighted'])
assert len(d)==501 and d.id.is_unique
d.to_csv(dest/'kki_fp_capped_weight_predictions.csv',index=False)
grid=pd.DataFrame(search,columns=['fold','weight','accuracy','kki_recall','kki_false_positives','chosen'])
grid.to_csv(dest/'kki_fp_capped_weight_selection.csv',index=False)
print(grid.groupby('fold').chosen.first())
for g in [d,d[d.site==3]]:
    for col in ['original','weighted']:
        pred=g[col]>=g.threshold
        print(len(g),col,'correct',sum(pred==g.label),'TP',sum(pred&(g.label==1)),'FP',sum(pred&(g.label==0)))
