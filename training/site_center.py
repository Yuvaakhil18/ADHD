"""Paired site centering experiment on the saved participant folds."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from evaluation.metrics import summarize
from training.systematic_study import output
from training.splits import check_no_leakage
from graphs.graph_utils import upper_triangle
from visualizations.plots import curves, confusion

def main():
    root = Path('results_site_center')
    z = dict(np.load('data/fc_dataset.npz', allow_pickle=True))
    folds = json.loads(Path('results_real/splits.json').read_text())['outer']
    check_no_leakage(folds, z['subject_id'])
    x = upper_triangle(z['fc']).astype(float)
    site = z['site']
    for k, fold in enumerate(folds):
        tr, te = map(np.array, (fold['train'], fold['test']))
        assert set(site[te]) <= set(site[tr])
        for name in ['original', 'centered']:
            features = x.copy()
            if name == 'centered':
                for s in np.unique(site[tr]):
                    features[site == s] -= x[tr[site[tr] == s]].mean(axis=0)
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=.0001, class_weight='balanced', solver='liblinear', random_state=42+k))
            model.fit(features[tr], z['y'][tr])
            p = model.predict_proba(features[te])[:, 1]
            output(root, name, k, z, te, p, dict(C=.0001, centered=name=='centered'))
    print(summarize(root/'preds',root/'tables').to_string(index=False))
    figs = root/'figures'
    figs.mkdir(exist_ok=True)
    curves(root/'preds',['original','centered'],figs)
    confusion(root/'preds','centered',figs)

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
