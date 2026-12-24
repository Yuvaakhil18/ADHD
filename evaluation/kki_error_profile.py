"""Describe KKI shared-threshold errors on development out-of-fold scores."""
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
root = Path('results_locked_audit')
p = pd.read_csv(root/'nested_threshold_predictions.csv').set_index('subject_id',verify_integrity=True)
k = p.query('site==3').copy()
k = k.join(pd.read_csv('data/subjects_real.csv').set_index('subject_id')[['age','sex']])
k = k.join(pd.read_csv('results_motion_pca/kki_source.csv').set_index('subject_id')[['dx','qc','frames','translation','rotation']])
assert len(k)==80 and k.notna().all().all() and ((k.dx>0)==k.label).all()
k['group']='controls'
k.loc[k.label==1,'group']='missed ADHD'
k.loc[(k.label==1)&(k.p_adhd>=k.threshold),'group']='detected ADHD'
cols=['p_adhd','age','translation','rotation','frames']
report=k.groupby('group')[cols].quantile([.25,.5,.75])
report.to_csv(root/'kki_error_quartiles.csv')
print(report.round(3))
for col in ['sex','frames','qc','dx']:
    print(pd.crosstab(k.group,k[col]))
print(p.groupby(['site','label']).p_adhd.median().round(3))
for fold,g in k.groupby('fold'):
    print(fold,g.groupby('label').p_adhd.median().round(3).to_dict(),roc_auc_score(g.label,g.p_adhd) if g.label.nunique()==2 else None)
print('KKI AUC',roc_auc_score(k.label,k.p_adhd))
print('correlations', {col:round(spearmanr(k[col],k.p_adhd).statistic,3) for col in ['age','sex','translation','rotation','frames']})
