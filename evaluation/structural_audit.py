"""Independent structural split and score audit. Does not load the competition test set."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing.structural_table import out,ids,z
from training.atlas_fusion import aligned
from evaluation.metrics import compute_metrics

def audit():
    d=np.load(out/'structural.npz')
    assert np.array_equal(d['ids'],ids) and len(set(ids))==502
    good=np.isfinite(d['x']).all(1)
    flags=pd.read_csv(out/'audit.csv',dtype={'subject_id':str})
    assert np.array_equal(flags.subject_id,ids)
    assert np.array_equal(good,flags.reason=='included') and (flags.anatomical_1[good]==1).all()
    rows=[]
    for scheme,src in [('grouped','results_real'),('loso','results_loso')]:
        dest=out/scheme
        splits=json.loads(Path(src,'splits.json').read_text())['outer']
        assert sorted(j for f in splits for j in f['test'])==list(range(len(ids)))
        for k,f in enumerate(splits):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(len(ids)))
            a,b=tr[good[tr]],te[good[te]]
            if scheme=='loso': assert set(z['site'][tr]).isdisjoint(z['site'][te])
            meta=json.loads((dest/'preds/fusion'/f'fold{k}.json').read_text())
            assert meta['train']==a.tolist() and meta['test']==b.tolist()
            assert sorted(i for v in meta['inner'] for i in v['val'])==sorted(a)
            for v in meta['inner']:
                assert sorted(v['train']+v['val'])==sorted(a)
                if scheme=='loso': assert set(z['site'][v['train']]).isdisjoint(z['site'][v['val']])
            assert meta['anatomical_share']==meta['grid'][np.argmax(np.mean(meta['inner_auc'],0))]
            with np.load(dest/f'fold{k}_scalers.npz') as stats:
                assert np.allclose(stats['amean'],d['x'][a].mean(0))
            ps={name:aligned(dest/'preds'/name/f'fold{k}.csv',b) for name in ('fusion','fc','anatomy')}
            ps['original']=aligned(Path('results_fc_probes/tangent')/scheme/'preds/tangent'/f'fold{k}.csv',te)
            ps['fallback']=aligned(dest/'full/preds/fallback'/f'fold{k}.csv',te)
            assert np.allclose(ps['fallback'][good[te]],ps['fusion'])
            assert np.allclose(ps['fallback'][~good[te]],ps['original'][~good[te]])
            for name,p in ps.items():
                ix=te if name in ('original','fallback') else b
                rows.append(dict(scheme=scheme,model=name,fold=k,n=len(ix),**compute_metrics(z['y'][ix],p)))
    r=pd.DataFrame(rows)
    r.to_csv(out/'checked.csv',index=False)
    print(r.groupby(['scheme','model']).accuracy.agg(['mean','std']).round(4))
if __name__=='__main__': audit()
