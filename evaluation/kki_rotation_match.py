"""Outcome-blind matching within KKI development participants."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from pathlib import Path
root = Path('results_locked_audit')
scores = pd.read_csv(root/'nested_threshold_predictions.csv').query('site==3').set_index('subject_id',verify_integrity=True)
motion = pd.read_csv('results_motion_pca/kki_source.csv').set_index('subject_id',verify_integrity=True).loc[scores.index]
assert len(motion)==80 and motion[['frames','rotation']].notna().all().all() and motion.label.equals(scores.label)
case = motion.query('label==1').sort_index()
control = motion.query('label==0').sort_index()
gap = np.abs(case.rotation.to_numpy()[:,None]-control.rotation.to_numpy())
same_length = case.frames.to_numpy()[:,None]==control.frames.to_numpy()
rows=[]
for limit in [.1,.25,.5]:
    # Dummy cost exceeds the maximum possible sum of eligible rotation gaps.
    cost = np.where(same_length & (gap<=limit+1e-12),gap,200.)
    cost = np.column_stack([cost,np.full((len(case),len(case)),100.)])
    for i,j in zip(*linear_sum_assignment(cost)):
        if j>=len(control): continue
        a,b=case.index[i],control.index[j]
        rows.append(dict(caliper=limit,case_id=a,control_id=b,frames=case.frames.iloc[i],rotation_gap=gap[i,j],
                         difference=scores.loc[a,'p_adhd']-scores.loc[b,'p_adhd']))
pairs=pd.DataFrame(rows)
pairs.to_csv(root/'kki_rotation_length_pairs.csv',index=False)
for limit,g in pairs.groupby('caliper'):
    d=g.difference
    print(limit,len(g),sum(d<0),sum(d==0),d.median(),d.mean(),g.rotation_gap.median(),g.frames.value_counts().to_dict(),binomtest(sum(d<0),sum(d!=0)).pvalue)
