"""Bounded exploratory sensitivity study; all feature selection is training-only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV
from connectivity.compute_fc import pearson_fc
from evaluation.metrics import compute_metrics

def main():
    out = Path('results_sensitivity'); out.mkdir(exist_ok=True)
    manifest = pd.read_csv('data/subjects_real.csv', dtype={'subject_id': str})
    manifest = manifest[manifest.included.astype(str).str.lower().isin(['true','1'])]
    rows, matrices = [], []
    for row in manifest.itertuples():
        path = Path('data/timeseries') / (row.subject_id + '.npy')
        if not path.exists(): continue
        ts = np.load(path)
        if ts.ndim != 2 or ts.shape[1] != 116 or not np.isfinite(ts).all() or len(ts) < 70: continue
        fc, flat = pearson_fc(ts)
        if flat > .05: continue
        rows.append({'subject_id':row.subject_id,'site':row.site,'label':int(row.label),'timepoints':len(ts)})
        matrices.append(fc)
    cohort = pd.DataFrame(rows); fc = np.stack(matrices)
    cohort.to_csv(out/'cohort.csv',index=False)
    original = np.load('data/fc_dataset.npz',allow_pickle=True)
    lookup = dict(zip(cohort.subject_id,range(len(cohort))))
    assert set(cohort.loc[cohort.timepoints>=100,'subject_id']) == set(original['subject_id'].astype(str))
    assert np.allclose(fc[[lookup[str(s)] for s in original['subject_id']]],original['fc'])
    iu=np.triu_indices(116,1); X=fc[:,iu[0],iu[1]]
    metrics=[]; selections=[]
    for cutoff in [100,70]:
        take=np.flatnonzero(cohort.timepoints.to_numpy()>=cutoff)
        c=cohort.iloc[take].reset_index(drop=True); x=X[take]; y=c.label.to_numpy(); sites=c.site.to_numpy()
        for fold,(tr,te) in enumerate(LeaveOneGroupOut().split(x,y,sites)):
            assert set(sites[tr]).isdisjoint(sites[te])
            pipe=Pipeline([('select',SelectKBest(f_classif)),('scale',StandardScaler()),('clf',LogisticRegression(class_weight='balanced',solver='liblinear',max_iter=3000,random_state=42))])
            search=GridSearchCV(pipe,{'select__k':[100,500,'all'],'clf__C':[.001,.01]},scoring='balanced_accuracy',cv=LeaveOneGroupOut(),n_jobs=1)
            search.fit(x[tr],y[tr],groups=sites[tr])
            p=search.predict_proba(x[te])[:,1]
            site=str(sites[te][0]); m=compute_metrics(y[te],p); m.update(cutoff=cutoff,site=site,n=len(te));metrics.append(m)
            selections.append({'cutoff':cutoff,'site':site,'params':search.best_params_,'inner_balanced_accuracy':search.best_score_})
            pred=c.iloc[te].copy();pred['p_adhd']=p;pred['p_healthy_control']=1-p;pred['predicted_class']=(p>=.5).astype(int)
            pred.to_csv(out/f'cutoff{cutoff}_site{site}_predictions.csv',index=False)
            pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
            (out/'selected_settings.json').write_text(json.dumps(selections,indent=2))
            print(f'cutoff={cutoff} site={site} n={len(te)} accuracy={m["accuracy"]:.3f} balanced={m["balanced_accuracy"]:.3f} AUC={m["roc_auc"]:.3f}',flush=True)

if __name__ == '__main__': main()
