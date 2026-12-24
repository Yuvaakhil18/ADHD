from pathlib import Path
import numpy as np
import pandas as pd
import json
from visualizations.plots import curves, confusion
z=np.load('data/fc_dataset.npz',allow_pickle=True)
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--tangent-models',action='store_true')
base=Path('results_tangent_models' if parser.parse_args().tangent_models else 'results_fc_probes')
rows=[]
for root in base.glob('*/*'):
    if not root.is_dir(): continue
    folds=json.loads((root/'splits.json').read_text())['outer']
    figs=root/'figures'
    figs.mkdir(exist_ok=True)
    names=[]
    for folder in (root/'preds').iterdir():
        scores=[]
        names.append(folder.name)
        seen=set()
        for k,f in enumerate(folds):
            d=pd.read_csv(folder/f'fold{k}.csv',dtype={'subject_id':str})
            for col,key in [('subject_id','subject_id'),('site','site'),('y_true','y')]:
                assert np.array_equal(d[col].astype(str),z[key][f['test']].astype(str))
            assert not seen.intersection(d.subject_id)
            seen.update(d.subject_id)
            assert np.allclose(d.p_adhd+d.p_healthy_control,1) and d.p_adhd.between(0,1).all()
            assert np.allclose(d.p_adhd,d.y_prob) and np.array_equal(d.predicted_class,d.p_adhd>=.5)
            if base.name=='results_tangent_models':
                assert not set(f['train']).intersection(f['test'])
                if root.name=='loso':
                    assert not set(z['site'][f['train']]).intersection(z['site'][f['test']])
                info=json.loads((folder/f'fold{k}.json').read_text())
                if folder.name!='gt':
                    assert sorted(i for pair in info['inner'] for i in pair['validation'])==sorted(f['train'])
                    for pair in info['inner']:
                        assert sorted(pair['train']+pair['validation'])==sorted(f['train'])
                        if root.name=='loso':
                            assert not set(z['site'][pair['train']]).intersection(z['site'][pair['validation']])
                    assert info['chosen']==info['grid'][np.argmax(np.mean(info['inner_auc'],axis=0))]
                from evaluation.metrics import compute_metrics
                rows.append(dict(scheme=root.name,model=folder.name,fold=k,n=len(d),chosen=info.get('chosen','fixed'),
                    **compute_metrics(d.y_true,d.y_prob)))
            scores.append((d.predicted_class==d.y_true).mean())
        assert len(seen)==502
        print(root.name,folder.name,np.round(scores,4),np.mean(scores))
        (figs/folder.name).mkdir(exist_ok=True)
        confusion(root/'preds',folder.name,figs/folder.name)
    curves(root/'preds',names,figs)

if rows: pd.DataFrame(rows).to_csv(base/'verified_metrics.csv',index=False)
