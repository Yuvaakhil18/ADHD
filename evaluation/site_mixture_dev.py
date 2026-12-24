"""Fit site-dependent convex mixtures from nested training predictions only."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from evaluation.metrics import compute_metrics

root = Path('results_locked_audit/adaptive_stack')
data = pd.read_csv(root/'scores.csv',dtype={'subject_id':str}).set_index('subject_id',verify_integrity=True)
weights = []
for k in range(5):
    inner = pd.read_csv(root/f'inner{k}.csv',dtype={'subject_id':str}).set_index('subject_id',verify_integrity=True)
    assert set(inner.index)==set(data.index[data.fold!=k])
    train = data.loc[inner.index,['site','label']]
    prob = expit(inner[['tangent','sage']].to_numpy())
    gap = prob[:,1]-prob[:,0]
    residual = train.label.to_numpy()-prob[:,0]
    # Minimize training Brier loss. Shrink site weights towards pooled by 40 pseudo-observations.
    pooled = np.clip(gap@residual/(gap@gap),0,1)
    penalty = 40*np.mean(gap**2)
    for loc in sorted(train.site.unique()):
        g = train.site.to_numpy()==loc
        w = np.clip((gap[g]@residual[g]+penalty*pooled)/(gap[g]@gap[g]+penalty),0,1)
        weights.append((k,loc,pooled,w))
        test = (data.fold==k)&(data.site==loc)
        data.loc[test,'mixed'] = (1-w)*data.loc[test,'p_adhd'] + w*data.loc[test,'sage']
assert data.mixed.notna().all()
pd.DataFrame(weights,columns=['fold','site','pooled','sage_weight']).to_csv(root/'site_weights.csv',index=False)
data['p_healthy_control']=1-data.mixed
data['predicted_class']=(data.mixed>=data.threshold).astype(int)
data.to_csv(root/'site_mixture.csv')
rows=[]
for scope,g in [('all',data),('KKI',data[data.site==3]),*data.groupby('fold')]:
    rows.append(dict(scope=scope,n=len(g),**compute_metrics(g.label,g.mixed,g.threshold.to_numpy())))
metrics=pd.DataFrame(rows)
metrics.to_csv(root/'site_metrics.csv',index=False)
print(metrics[['scope','accuracy','tp','fp','tn','fn','roc_auc']])
