"""Nested kernel ridge on subject-local connectivity, with training-only calibration."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
from training.splits import make_inner_splits, check_no_leakage
from training.systematic_study import output
from evaluation.metrics import summarize
from graphs.graph_utils import upper_triangle
from visualizations.plots import confusion, curves

def score(kernel, train, test, penalty, y):
    block = kernel[np.ix_(train, train)]
    target = y[train] - y[train].mean()
    weights = solve(block + penalty*np.eye(len(train)), target, assume_a='pos')
    return (kernel[np.ix_(test, train)] - block.mean(0)) @ weights

def main():
    z = dict(np.load('data/fc_dataset.npz', allow_pickle=True))
    y, site, ids = z['y'], z['site'], z['subject_id']
    cache = np.load('results_nested_grouped/connectivity.npz')
    kernels = {}
    for name in ['pearson','partial','shrinkage','fisher']:
        x = upper_triangle(cache[name]).astype(float)
        x -= x.mean(1,keepdims=True)
        x /= np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)
        kernels[name] = x @ x.T
    for scheme, source in [('grouped','results_real'),('loso','results_loso')]:
        root = Path('results_kernel_'+scheme)
        root.mkdir(exist_ok=True)
        splits = (Path(source)/'splits.json').read_text()
        folds = json.loads(splits)['outer']
        check_no_leakage(folds,ids)
        (root/'splits.json').write_text(splits)
        for k, fold in enumerate(folds):
            tr,te = np.array(fold['train']),np.array(fold['test'])
            if scheme=='grouped':
                inner = make_inner_splits(tr,y,site,ids,3,.2,42+k,True)
            else:
                assert set(site[tr]).isdisjoint(site[te])
                inner = [(tr[a],tr[b]) for a,b in LeaveOneGroupOut().split(tr,y[tr],site[tr])]
            records = []
            for name, kernel in kernels.items():
                for penalty in [.1,1.,10.]:
                    val = np.zeros(len(y))
                    for a,b in inner:
                        val[b] = score(kernel,a,b,penalty,y)
                    quality = np.mean([balanced_accuracy_score(y[b],val[b]>=0) for a,b in inner])
                    records.append(dict(feature=name,penalty=penalty,inner_balanced_accuracy=quality))
            best = max(records,key=lambda r:r['inner_balanced_accuracy'])
            matrix = kernels[best['feature']]
            val = np.zeros(len(y))
            for a,b in inner:
                val[b] = score(matrix,a,b,best['penalty'],y)
            cal = LogisticRegression(C=1.,class_weight='balanced').fit(val[tr,None],y[tr])
            raw = score(matrix,tr,te,best['penalty'],y)
            p = cal.predict_proba(raw[:,None])[:,1]
            output(root,'kernel',k,z,te,p,dict(best=best,search=records))
        summarize(root/'preds',root/'tables')
        print(scheme,pd.read_csv(root/'tables/summary_mean_std.csv').to_string(index=False))
        figs = root/'figures'
        figs.mkdir(exist_ok=True)
        confusion(root/'preds','kernel',figs)
        curves(root/'preds',['kernel'],figs)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
