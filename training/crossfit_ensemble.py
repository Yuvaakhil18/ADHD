"""Cross-fit three fixed learners within each saved outer training fold."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from graphs.graph_utils import FeatureScaler, build_graphs, upper_triangle
from training.trainer import train_classifier, predict
from training.splits import check_no_leakage, make_inner_splits
from training.systematic_study import output
from models.factory import build_model
from evaluation.metrics import summarize
from utils import load_config, seed_all

root = Path('results_calibration')
cfg = load_config('configs/config_real_full.yaml')
z = dict(np.load('data/fc_dataset.npz',allow_pickle=True))
y, ids = z['y'], z['subject_id'].astype(str)
folds = json.loads(Path('results_real/splits.json').read_text())['outer']
names = ['lr','gat','gt']
cfg['model'].update(heads=2,layers=1,d=16)
cfg['train'].update(batch_size=32,lr=.001)
epochs = 4

def fit_predict(tr, te, seed):
    lr = make_pipeline(StandardScaler(),LogisticRegression(
        C=.0001,class_weight='balanced',solver='liblinear',random_state=seed))
    lr.fit(edges[tr],y[tr])
    scores = [lr.predict_proba(edges[te])[:,1]]
    scale = FeatureScaler().fit(nodes[tr])
    train, test = scale.transform(nodes[tr]), scale.transform(nodes[te])
    for name in ['gat','gt_nopre']:
        seed_all(seed)
        model = build_model(name,116,cfg['model'])
        train_classifier(model,train,adj[tr],y[tr],cfg['train'],'cpu',seed,epochs=epochs)
        scores.append(predict(model,test,adj[te],'cpu')[0])
    return np.column_stack(scores)

def run(k, fold, inner=None):
    tr, te = np.array(fold['train']),np.array(fold['test'])
    if inner is None:
        inner = make_inner_splits(tr,y,z['site'],ids,3,.2,42+k,True)
    oof = np.full((len(y),3),np.nan)
    for i,(a,b) in enumerate(inner):
        assert set(a)|set(b)==set(tr) and set(ids[a]).isdisjoint(ids[b])
        assert np.isnan(oof[b]).all()
        oof[b] = fit_predict(a,b,42+10*k+i)
    assert np.isfinite(oof[tr]).all() and np.isnan(oof[te]).all()
    pd.DataFrame(oof[tr],columns=names,index=ids[tr]).to_csv(root/f'inner{k}.csv',index_label='subject_id')
    test = fit_predict(tr,te,42+10*k+3)
    for i,name in enumerate(names):
        output(root,name,k,z,te,test[:,i],{})
    output(root,'mean',k,z,te,test.mean(1),{})
    for name,cols in [('platt_lr',[0]),('platt_gat',[1]),('platt_gt',[2]),('stack',[0,1,2])]:
        def logits(x):
            p = np.clip(x[:,cols],1e-6,1-1e-6)
            return np.log(p/(1-p))
        meta = LogisticRegression(C=1).fit(logits(oof[tr]),y[tr])
        p = meta.predict_proba(logits(test))[:,1]
        output(root,name,k,z,te,p,dict(weights=meta.coef_.tolist(),intercept=meta.intercept_.tolist()))
    print('completed',k,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    check_no_leakage(folds,ids)
    assert len(set(ids))==len(ids)==502
    root.mkdir(exist_ok=True)
    (root/'protocol.json').write_text(json.dumps(dict(epochs=epochs,model=cfg['model'],graph=cfg['graph'],
        inner=3,outer='results_real/splits.json',pretraining=False,threshold=.5,features=names),indent=2))
    nodes,adj = build_graphs(z['fc'],cfg['graph'])
    edges = upper_triangle(z['fc'])
    with threadpool_limits(limits=1):
        for k,fold in enumerate(folds):
            run(k,fold)
    summarize(root/'preds',root/'tables')

