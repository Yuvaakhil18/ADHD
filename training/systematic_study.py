"""Exploratory nested study. Fixed outer splits; selection uses inner data only."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from evaluation.metrics import compute_metrics, summarize
from graphs.graph_utils import upper_triangle
from models.baselines import make_estimator
from training.splits import check_no_leakage, make_inner_splits
from utils import load_config

ARMS = {'pearson':('pearson','all'), 'fisher':('fisher','all'),
        'shrinkage':('shrinkage','all'), 'partial':('partial','all'), 'select500':('pearson',500)}

def cache_features(z, root):
    p=root/'connectivity.npz'
    if p.exists(): return dict(np.load(p))
    f=z['fc']; fish=np.arctanh(np.clip(f,-.999999,.999999));
    for a in fish: np.fill_diagonal(a,1)
    shrink=[];partial=[]
    for sid in z['subject_id']:
        ts=np.load(Path('data/timeseries')/(str(sid)+'.npy'))
        ts=(ts-ts.mean(0))/(ts.std(0)+1e-8)
        cov=LedoitWolf().fit(ts).covariance_; d=np.sqrt(np.diag(cov));shrink.append(cov/np.outer(d,d))
        inv=np.linalg.inv(cov);d=np.sqrt(np.diag(inv));a=-inv/np.outer(d,d);np.fill_diagonal(a,1);partial.append(a)
    out={'pearson':f,'fisher':fish.astype('float32'),'shrinkage':np.array(shrink,dtype='float32'),'partial':np.array(partial,dtype='float32')}
    np.savez_compressed(p,**out);return out

def output(root, name, k, z, te, p, extra):
    d=root/'preds'/name;d.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'subject_id':z['subject_id'][te],'site':z['site'][te],'y_true':z['y'][te],
        'y_prob':p,'predicted_class':(p>=.5).astype(int),'p_adhd':p,'p_healthy_control':1-p}).to_csv(d/f'fold{k}.csv',index=False)
    (d/f'fold{k}.json').write_text(json.dumps(extra,indent=2,default=float))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scheme',choices=['grouped','loso'],default='grouped');args=ap.parse_args()
    root=Path('results_nested_'+args.scheme);root.mkdir(exist_ok=True)
    z=dict(np.load('data/fc_dataset.npz',allow_pickle=True))
    source=Path('results_real/splits.json' if args.scheme=='grouped' else 'results_loso/splits.json')
    folds=json.loads(source.read_text())['outer'];check_no_leakage(folds,z['subject_id'])
    protocol={'outer_split_source':str(source),'subject_order':z['subject_id'].astype(str).tolist(),
        'data_sha256':hashlib.sha256(Path('data/fc_dataset.npz').read_bytes()).hexdigest(),
        'arms':ARMS,'C':[.0001,.001,.01,.1],'selection_metric':'roc_auc','inner_folds':3,
        'note':'Exploratory; prior outer results have already been inspected. No outer metric selects settings.'}
    if (root/'protocol.json').exists() and json.loads((root/'protocol.json').read_text())!=json.loads(json.dumps(protocol)):
        raise ValueError('Protocol differs from existing output; use a new directory')
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2));(root/'splits.json').write_text(source.read_text())
    with threadpool_limits(limits=2):
        fc=cache_features(z,Path('results_nested_grouped'))
        X={name:upper_triangle(a) for name,a in fc.items()}
        for k,f in enumerate(folds):
            tr=np.array(f['train']);te=np.array(f['test']);y=z['y']
            if args.scheme=='grouped':
                inner=make_inner_splits(tr,y,z['site'],z['subject_id'],3,.2,42+k,True)
                cv=[(np.searchsorted(tr,a),np.searchsorted(tr,b)) for a,b in inner]
            else: cv=list(LeaveOneGroupOut().split(X['pearson'][tr],y[tr],z['site'][tr]))
            records=[];fitted=[]
            for arm,(feature,count) in ARMS.items():
                pipe=Pipeline([('select',SelectKBest(f_classif,k=count)),('scale',StandardScaler()),('clf',LogisticRegression(max_iter=3000,solver='liblinear',class_weight='balanced',random_state=42+k))])
                search=GridSearchCV(pipe,{'clf__C':protocol['C']},cv=cv,scoring='roc_auc',refit=True,n_jobs=1)
                search.fit(X[feature][tr],y[tr]);p=search.predict_proba(X[feature][te])[:,1]
                rec={'arm':arm,'feature':feature,'inner_auc':search.best_score_,'best':search.best_params_,
                     'inner_search':{key:np.asarray(search.cv_results_[key]).tolist() for key in ['mean_test_score','std_test_score','rank_test_score']}}
                records.append(rec);fitted.append((search,p))
                output(root,'lr_'+arm,k,z,te,p,rec)
            selected=int(np.argmax([r['inner_auc'] for r in records]));rec=records[selected];feature=rec['feature']
            output(root,'logreg_nested',k,z,te,fitted[selected][1],{'selected':rec,'all_arms':records})
            # A prespecified site-only comparator uses prevalence from outer training subjects.
            prevalence={s:float(y[tr][z['site'][tr]==s].mean()) for s in np.unique(z['site'][tr])}
            p=np.array([prevalence.get(s,float(y[tr].mean())) for s in z['site'][te]])
            output(root,'site_only',k,z,te,p,{'fallback_training_prevalence':float(y[tr].mean())})
            for model,grid in [('svm',[.0001,.001,.01,.1]),('mlp',[.001,.01,.1])]:
                est,param=make_estimator(model,42+k)
                # Feature choice from LR is made using outer-training data only.
                count=ARMS[rec['arm']][1]
                est.steps.insert(0,('select',SelectKBest(f_classif,k=count)))
                search=GridSearchCV(est,{param:grid},cv=cv,scoring='roc_auc',refit=True,n_jobs=1)
                search.fit(X[feature][tr],y[tr]);p=search.predict_proba(X[feature][te])[:,1]
                output(root,model+'_nested',k,z,te,p,{'feature_selection':rec,'best':search.best_params_,'inner_auc':search.best_score_})
            print(f'{args.scheme} fold {k}: completed nested classical candidates; chosen by inner AUC: {rec["arm"]}',flush=True)
    print(summarize(root/'preds',root/'tables').to_string(index=False))

if __name__=='__main__': main()
