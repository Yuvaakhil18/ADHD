"""Compare a fixed threshold with training-only site-weighted threshold selection."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.metrics import compute_metrics

z = np.load('data/fc_dataset.npz',allow_pickle=True)
ids,y,site = z['subject_id'].astype(str),z['y'],z['site']
assert len(set(ids))==len(ids)==502

def choose(p,tr):
    def score(t):
        ok = (p>=t)==y[tr]
        groups = [site[tr]==s for s in np.unique(site[tr])]
        return np.mean([ok[g].mean() for g in groups]),np.mean([ok[g & (y[tr]==1)].mean() for g in groups])
    minimum=score(.5)[1]
    trials=[(t,*score(t)) for t in np.arange(12,29)/40]
    return max((r for r in trials if r[2]>=minimum),key=lambda r:(r[1],-abs(r[0]-.5)))[0]

def run(source,split,loso):
    root=Path(source)
    out=root/'threshold_check'
    out.mkdir(exist_ok=True)
    folds=json.loads(Path(split,'splits.json').read_text())['outer']
    rows=[]
    assert sorted(i for f in folds for i in f['test'])==list(range(len(ids)))
    for k,f in enumerate(folds):
        tr,te=np.array(f['train']),np.array(f['test'])
        assert sorted(np.r_[tr,te])==list(range(len(ids)))
        if loso: assert set(site[tr]).isdisjoint(site[te])
        inner=pd.read_csv(root/f'inner{k}.csv',dtype={'subject_id':str})
        assert np.array_equal(inner.subject_id,ids[tr])
        p=inner[['lr','gat','gt']].to_numpy()
        assert np.isfinite(p).all()
        chosen=choose(p.mean(1),tr)
        for name in ['lr','gat','gt','stack','mean','adaptive']:
            d=pd.read_csv(root/'preds'/('mean' if name=='adaptive' else name)/f'fold{k}.csv',dtype={'subject_id':str})
            assert np.array_equal(d.subject_id,ids[te]) and np.array_equal(d.y_true,y[te])
            assert np.allclose(d.y_prob,d.p_adhd) and np.allclose(d.p_adhd+d.p_healthy_control,1)
            assert d.p_adhd.between(0,1).all() and np.array_equal(d.predicted_class,d.y_prob>=.5)
            t=chosen if name=='adaptive' else .5
            if name=='adaptive':
                d['predicted_class']=(d.y_prob>=t).astype(int)
                d['threshold']=t
                d.to_csv(out/f'fold{k}.csv',index=False)
            rows.append(dict(model=name,fold=k,site=site[te[0]] if loso else 'mixed',n=len(te),threshold=t,**compute_metrics(y[te],d.y_prob,t)))
    df=pd.DataFrame(rows)
    df.to_csv(out/'folds.csv',index=False)
    stats=df.groupby('model')[['accuracy','balanced_accuracy','recall_sensitivity','specificity','roc_auc','precision','f1','brier']].agg(['mean','std'])
    stats.to_csv(out/'summary.csv')
    if loso:
        from visualizations.plots import curves, confusion
        figs=root/'figures'
        figs.mkdir(exist_ok=True)
        curves(root/'preds',['gt','gat','lr','mean','stack'],figs)
        for name in ['mean','stack']:
            (figs/name).mkdir(exist_ok=True)
            confusion(root/'preds',name,figs/name)
    print(source,stats.xs('mean',axis=1,level=1).round(4).to_string())
    print(df[df.model.isin(['mean','adaptive'])][['model','site','threshold','accuracy','tn','fp','fn','tp']].to_string(index=False))
if __name__=='__main__':
    run('results_calibration','results_real',False)
    if '--grouped-only' not in sys.argv: run('results_ensemble_loso','results_loso',True)

