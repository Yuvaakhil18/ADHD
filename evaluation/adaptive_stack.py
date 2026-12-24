"""Nested stacking on the 501 matched development participants. Run from project root."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import hilbert
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluation.development_checks import dest, folds, ids, site, y
from evaluation.metrics import compute_metrics
from training.enriched_models import MeanSAGE, fit
from training.motion_pca import features, spectral
from training.paired_atlas import data, digest

root = dest / 'adaptive_stack'
columns = ['tangent', 'sage', 'temporal', 'structural']


def prepare():
    protocol = json.loads(Path('results_nested_grouped/protocol.json').read_text())
    assert protocol['subject_order'] == ids.tolist() and protocol['data_sha256'] == digest(data)
    cov = np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)
    extra = np.load('results_enriched/nodes.npz')
    anatomy = np.load('results_structural53/structural.npz')
    assert all(np.array_equal(d['ids'], ids) for d in [extra, anatomy])
    matrices, edges, amplitude = [], [], []
    for sid in ids:
        ts = np.load(f'data/timeseries/{sid}.npy').astype(float)
        amplitude.append(np.log(ts.std(0) / np.median(ts.std(0))))
        phase = np.exp(1j*np.angle(hilbert(ts-ts.mean(0), axis=0)))
        plv = np.abs(phase.conj().T @ phase)/len(ts)
        np.fill_diagonal(plv, 0)
        mask = plv >= np.partition(plv, -15, axis=1)[:, -15, None]
        matrices.append(plv)
        edges.append(mask | mask.T)
    nodes = np.concatenate([np.stack(matrices), extra['v']], axis=2).astype('float32')
    temporal = np.column_stack([extra['v'].reshape(len(ids), -1), amplitude])
    assert np.isfinite(temporal).all()
    return cov, spectral(cov, np.log), nodes, torch.tensor(np.stack(edges)), temporal, anatomy['x']


def linear_score(x, v, labels, scale):
    model = LogisticRegression(class_weight='balanced', max_iter=1000)
    return model.fit(x*scale, labels).decision_function(v*scale)


def base_scores(train, test, seed, arrays):
    assert set(ids[train]).isdisjoint(ids[test])
    cov, logs, nodes, adj, temporal, anatomy = arrays
    x, v = features(cov, logs, train, test)
    tangent = linear_score(x, v, y[train], .01)
    torch.manual_seed(seed)
    mean = nodes[train].mean(0)
    scale = nodes[train].std(0).clip(min=1e-6)

    def normalized(index):
        return torch.tensor((nodes[index]-mean)/scale, dtype=torch.float32)

    network = MeanSAGE(nodes.shape[-1])
    fit(network, [(normalized(train), adj[train])], y[train], seed)
    network.eval()
    with torch.no_grad():
        logits = network(normalized(test), adj[test])[0]
        sage = (logits[:,1]-logits[:,0]).numpy()
    scores = [tangent, sage]
    for block in [temporal, anatomy]:
        usable = np.isfinite(block).all(1)
        a = train[usable[train]]
        present = usable[test]
        b = test[present]
        scaler = StandardScaler().fit(block[a])
        # Neutral log odds for participants without a structural scan.
        score = np.zeros(len(test))
        score[present] = linear_score(scaler.transform(block[a]), scaler.transform(block[b]),
                                      y[a], np.sqrt(.667/block.shape[1]))
        scores.append(score)
    return np.column_stack(scores)


def run():
    root.mkdir(exist_ok=True)
    prior = pd.read_csv(dest/'plv_sage_predictions.csv', dtype={'subject_id':str}).set_index('subject_id',verify_integrity=True)
    eligible = np.isin(ids, prior.index)
    assert eligible.sum() == len(prior) == 501 and len(set(ids)) == len(ids)
    arrays = prepare()
    parts = []
    for k, fold in enumerate(folds):
        tr, te = [np.array(fold[key])[eligible[fold[key]]] for key in ('train','test')]
        assert set(ids[tr]).isdisjoint(ids[te]) and len(tr)+len(te)==501
        inner = StratifiedGroupKFold(3,shuffle=True,random_state=42+k)
        oof = np.full((len(tr),4),np.nan)
        for j,(a,b) in enumerate(inner.split(tr,site[tr]*10+y[tr],ids[tr])):
            assert np.isnan(oof[b]).all()
            oof[b] = base_scores(tr[a],tr[b],100*k+j,arrays)
        assert np.isfinite(oof).all()
        held = base_scores(tr,te,100*k+3,arrays)
        frame = prior.loc[ids[te],['fold','site','label','p_adhd','threshold','sage']].copy()
        assert (frame.fold==k).all() and np.array_equal(frame.label,y[te])
        assert np.allclose(1/(1+np.exp(-held[:,:2])),frame[['p_adhd','sage']],atol=1e-6)
        pd.DataFrame(oof,index=ids[tr],columns=columns).to_csv(root/f'inner{k}.csv',index_label='subject_id')
        scaler = StandardScaler().fit(oof)
        for name, count in [('stack',2),('with_temporal',3),('with_structural',4)]:
            model = LogisticRegression(C=.1)
            model.fit(scaler.transform(oof)[:,:count],y[tr])
            frame[name] = model.predict_proba(scaler.transform(held)[:,:count])[:,1]
        parts.append(frame)
        print('Completed fold', k,flush=True)
    d = pd.concat(parts,verify_integrity=True)
    assert len(d)==501
    d.to_csv(root/'scores.csv')
    rows=[]
    for scope,g in [('all',d),('KKI',d[d.site==3]),*d.groupby('fold')]:
        for name in ['original','tangent_fixed','stack','with_temporal','with_structural']:
            p = g.p_adhd if name in ('original','tangent_fixed') else g[name]
            threshold = g.threshold.to_numpy() if name=='original' else .5
            rows.append(dict(scope=scope,model=name,n=len(g),**compute_metrics(g.label,p,threshold)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(root/'metrics.csv',index=False)
    print(metrics[['scope','model','accuracy','roc_auc','tp','fp']].head(10).round(4).to_string(index=False))


if __name__ == '__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run()
