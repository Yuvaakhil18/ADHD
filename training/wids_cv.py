"""WiDS TRAIN_NEW only. Run prepare, classical, graphs, then report."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from evaluation.verify_wids_archive import worksheet
from training.splits import make_outer_splits, make_inner_splits, check_no_leakage

SOURCE = Path('widsdatathon2025/TRAIN_NEW')
ROOT = Path('data/wids_cv_v1')
REPORT = Path('results_wids_cv_v1')
SEED = 42
GRAPH = dict(mode='topk_percent', value=20, use_abs=True, self_loops=False)
MODEL = dict(d=16, heads=2, layers=2, ff_mult=2, dropout=.15)
TRAIN = dict(batch_size=16, pretrain_epochs=1, pretrain_lr=.001, weight_decay=.01,
             mask_ratio=.15, lambda_node=1., lambda_adj=1., lr=.001, finetune_epochs=4)
MODES = ['background','questionnaire']


def sheet(pattern):
    path, = SOURCE.glob(pattern)
    rows = worksheet(path.read_bytes())
    header = next(rows)
    df = pd.DataFrame(rows).rename(columns=header).set_index('participant_id',verify_integrity=True)
    assert df.index.notna().all()
    return df.apply(pd.to_numeric, errors='raise')


def prepare():
    labels = sheet('TRAINING_SOLUTIONS.xlsx').sort_index()
    quant = sheet('*QUANTITATIVE*.xlsx')
    cat = sheet('*CATEGORICAL*.xlsx')
    matrix, = SOURCE.glob('*CONNECTOME*.csv')
    frame = pd.read_csv(matrix, dtype={'participant_id':str}).set_index('participant_id',verify_integrity=True)
    ids = labels.index.to_numpy(dtype=str)
    assert len(ids)==1213 and all(set(df.index)==set(ids) for df in (frame,cat,quant))
    y = labels.ADHD_Outcome.to_numpy(dtype=int)
    assert np.bincount(y).tolist()==[382,831]
    i,j = np.triu_indices(200,1)
    names = [f'{a}throw_{b}thcolumn' for a,b in zip(i,j)]
    assert set(frame.columns)==set(names)
    edges = frame.loc[ids,names].to_numpy(dtype='float32')
    assert np.isfinite(edges).all() and (edges.std(1)>0).all()
    assert len({hashlib.sha256(row.tobytes()).digest() for row in edges})==len(ids)
    quant = quant.loc[ids].copy()
    quant.loc[quant.MRI_Track_Age_at_Scan<=0,'MRI_Track_Age_at_Scan']=np.nan
    cat = cat.loc[ids]
    basic = pd.concat([quant.filter(regex='^(APQ_|MRI_Track_Age_at_Scan|EHQ_|ColorVision_)'),
                       cat.filter(regex='^Barratt_')],axis=1)
    expanded = pd.concat([basic,quant.filter(regex='^SDQ_')],axis=1)
    assert basic.shape[1]==13 and expanded.shape[1]==22
    site = cat.MRI_Track_Scan_Location.fillna(-1).to_numpy(dtype=int)
    folds = make_outer_splits(y,site,ids,5,SEED,False)
    check_no_leakage(folds,ids)
    for k,f in enumerate(folds):
        fit,cal = make_inner_splits(f['train'],y,site,ids,1,.2,SEED+k,False)[0]
        assert set(fit).isdisjoint(cal) and sorted([*fit,*cal])==sorted(f['train'])
        f.update(fit=fit.tolist(),cal=cal.tolist())
        print(k,len(fit),len(cal),np.bincount(y[f['test']]))
    ROOT.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    np.savez(ROOT/'inputs.npz',ids=ids,y=y,site=site,edges=edges,background=basic.to_numpy(float),
             questionnaire=expanded.to_numpy(float))
    (ROOT/'folds.json').write_text(json.dumps(folds))
    hashes = {}
    for path in SOURCE.iterdir():
        if path.is_file():
            with path.open('rb') as stream:
                hashes[path.name]=hashlib.file_digest(stream,'sha256').hexdigest()
    protocol = dict(seed=SEED,files=hashes,background=list(basic),questionnaire=list(expanded),
                    graph=GRAPH,model=MODEL,training=TRAIN,cutoff=.5,
                    split='5 stratified participant folds, 20% of outer train reserved for calibration and late fusion')
    (REPORT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print('FC range',edges.min(),edges.max())


def load():
    with np.load(ROOT/'inputs.npz') as f:
        data = dict(f)
    folds = json.loads((ROOT/'folds.json').read_text())
    check_no_leakage(folds,data['ids'])
    for f in folds:
        assert sorted(f['fit']+f['cal']+f['test'])==list(range(len(data['ids'])))
    return data,folds


def classical():
    data,folds = load()
    y = data['y']
    for k,f in enumerate(folds):
        a,b = f['fit'],f['cal']+f['test']
        scores = {}
        for mode in MODES:
            model = make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                                  LogisticRegression(C=.25,max_iter=1000))
            model.fit(data[mode][a],y[a])
            scores[mode] = model.decision_function(data[mode][b])
        scale = StandardScaler().fit(data['edges'][a])
        x = scale.transform(data['edges'][a])
        v = scale.transform(data['edges'][b])
        models = dict(logreg=LogisticRegression(C=.0001,class_weight='balanced',max_iter=500),
                      svm=LinearSVC(C=.00005,dual=True,class_weight='balanced',random_state=SEED+k),
                      mlp=MLPClassifier(hidden_layer_sizes=(32,),alpha=.1,max_iter=60,
                                        random_state=SEED+k,batch_size=64))
        for name,model in models.items():
            model.fit(x,y[a])
            if name=='mlp':
                p = model.predict_proba(v)
                with np.errstate(divide='ignore'):
                    scores[name] = np.log(p[:,1])-np.log(p[:,0])
            else:
                scores[name] = model.decision_function(v)
        np.savez(ROOT/f'classical{k}.npz',ids=data['ids'][b],**scores)
        print('Classical fold',k,flush=True)


def graphs():
    import time
    import torch
    from graphs.graph_utils import FeatureScaler, build_graphs
    from models.factory import build_model
    from training.trainer import pretrain_encoder, train_classifier, predict

    data,folds = load()
    i,j = np.triu_indices(200,1)
    matrices = np.zeros((len(data['ids']),200,200),dtype='float32')
    matrices[:,i,j] = matrices[:,j,i] = data.pop('edges')
    nodes,adj = build_graphs(matrices,GRAPH)
    del matrices
    torch.set_num_threads(4)
    for k,f in enumerate(folds):
        a,b = f['fit'],f['cal']+f['test']
        scale = FeatureScaler().fit(nodes[a])
        x = scale.transform(nodes[a])
        v = scale.transform(nodes[b])
        train_adj = adj[a]
        for name in ['gcn','gat','gt_full']:
            start = time.monotonic()
            seed = SEED+k
            torch.manual_seed(seed)
            net = build_model(name,200,MODEL)
            if name=='gt_full':
                losses = pretrain_encoder(net,x,train_adj,TRAIN,'cpu',seed)
                print('Pretraining',k,losses,flush=True)
            history,_ = train_classifier(net,x,train_adj,data['y'][a],TRAIN,'cpu',seed)
            prob,_ = predict(net,v,adj[b],'cpu',batch_size=16)
            assert np.isfinite(prob).all()
            prob = np.clip(prob.astype(float),1e-6,1-1e-6)
            np.savez(ROOT/f'{name}{k}.npz',ids=data['ids'][b],score=np.log(prob/(1-prob)),
                     loss=history['train_loss'])
            print('Graph fold',k,name,round(time.monotonic()-start,1),'sec',flush=True)


def report():
    from evaluation.metrics import compute_metrics
    from scipy.stats import binomtest

    data,folds = load()
    y = data['y']
    parts = []
    for k,f in enumerate(folds):
        cal, test = f['cal'], f['test']
        order = data['ids'][cal+test]
        with np.load(ROOT/f'classical{k}.npz') as scores:
            assert np.array_equal(scores['ids'],order)
            raw = {name:scores[name] for name in scores.files if name!='ids'}
        raw['mlp'] = np.clip(raw['mlp'],-14.,14.)
        for name in ['gcn','gat','gt_full']:
            with np.load(ROOT/f'{name}{k}.npz') as graph:
                assert np.array_equal(graph['ids'],order)
                raw[name] = graph['score']
        assert all(np.isfinite(values).all() for values in raw.values())
        frame = pd.DataFrame(dict(participant_id=data['ids'][test], fold=k, site=data['site'][test],
                                  label=y[test], majority=y[f['train']].mean()))
        for name in ['metadata','logreg','svm','mlp','gcn','gat','gt_full']:
            for mode in ['imaging',*MODES]:
                if name=='metadata' and mode=='imaging':
                    continue
                inputs = [] if name=='metadata' else [raw[name]]
                if mode!='imaging':
                    inputs.append(raw[mode])
                scores = np.column_stack(inputs)
                calibrator = make_pipeline(StandardScaler(),LogisticRegression(C=.25))
                calibrator.fit(scores[:len(cal)],y[cal])
                frame[name+'_'+mode] = calibrator.predict_proba(scores[len(cal):])[:,1]
        parts.append(frame)
    d = pd.concat(parts,ignore_index=True)
    assert d.participant_id.is_unique and len(d)==len(y)
    records = []
    predictions = []
    for name in d.columns[4:]:
        p = d[name]
        assert p.between(0,1).all()
        predictions.append(d.iloc[:,:4].assign(model=name,p_adhd=p,p_other_none=1-p,
                                               predicted_class=(p>=.5).astype(int)))
        for scope,groups in [('all',[('overall',d)]),('fold',d.groupby('fold')),('site',d.groupby('site'))]:
            for group,g in groups:
                metrics = compute_metrics(g.label.to_numpy(),g[name].to_numpy())
                correct = metrics['tn']+metrics['tp']
                low,high = binomtest(correct,len(g)).proportion_ci(method='wilson')
                records.append(dict(model=name,scope=scope,group=group,n=len(g),correct=correct,
                                    ci_low=low,ci_high=high,**metrics))
    pd.concat(predictions).to_csv(ROOT/'predictions.csv',index=False)
    metrics = pd.DataFrame(records)
    metrics.to_csv(REPORT/'breakdown.csv',index=False)
    stats = metrics.query("scope=='fold'").groupby('model').accuracy.agg(['mean','std'])
    table = metrics.query("scope=='all'").set_index('model').join(stats)
    table.to_csv(REPORT/'summary.csv')
    print(table[['correct','accuracy','recall_sensitivity','specificity','balanced_accuracy','roc_auc','std']].round(4).to_string())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    stages = dict(prepare=prepare,classical=classical,graphs=graphs,report=report)
    parser.add_argument('stage',choices=stages)
    with threadpool_limits(limits=2):
        stages[parser.parse_args().stage]()
