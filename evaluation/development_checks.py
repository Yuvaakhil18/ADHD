"""Read-only development audit, stages 1-6."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from training.paired_atlas import ids,z,parse,digest,data
from training.splits import make_inner_splits,check_no_leakage,make_outer_splits
from connectivity.compute_fc import pearson_fc
from graphs.graph_utils import upper_triangle,build_graphs
from training.run_probes import shrink
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from evaluation.metrics import compute_metrics
from utils import load_config
from threadpoolctl import threadpool_limits
dest=Path('results_locked_audit')
real=Path('results_real')
cfg=load_config('configs/config_real_full.yaml')
folds=json.loads((real/'splits.json').read_text())['outer']
site,y,fc=z['site'],z['y'],z['fc']
def inner(k,tr):
    return make_inner_splits(tr,y,site,ids,1,.2,cfg['seed']+k,True)
def audit():
    dest.mkdir(exist_ok=True)
    raw=Path('data/raw/aal')
    d=pd.read_csv('data/raw/phenotypic/adhd200_preprocessed_phenotypics.tsv',sep='\t').set_index('ScanDir ID')
    d['DX']=pd.to_numeric(d.DX,errors='coerce')
    table=pd.read_csv('data/subjects_real.csv').set_index('subject_id')
    assert d.index.is_unique and table.index.is_unique and len(set(ids))==502
    ph=pd.concat([pd.read_csv(p,encoding='latin1') for p in raw.glob('*/*phenotypic.csv')]).set_index('ScanDir ID')
    for frame in [d,ph]:
        f=frame.loc[ids.astype(int)]
        assert np.array_equal(f.DX.map({0:0,1:1,2:1,3:1}),y) and np.array_equal(f.Site,site)
    assert np.array_equal(table.loc[ids.astype(int),'label'],y)
    print('1 label/site alignment',len(ids),d.loc[ids.astype(int)].DX.value_counts().to_dict())
    balance=[]
    for k,f in enumerate(folds):
        a,b=f['train'],f['test']
        balance.append([k,*np.bincount(y[a]),*np.bincount(y[b]),np.mean(y[b]==np.bincount(y[a]).argmax())])
    bal=pd.DataFrame(balance,columns='fold train_HC train_ADHD test_HC test_ADHD majority_accuracy'.split())
    bal.to_csv(dest/'balance.csv',index=False)
    print('2',np.bincount(y),bal.to_string(index=False))
    check_no_leakage(folds,ids)
    assert sorted(i for f in folds for i in f['test'])==list(range(502))
    print('3 regenerated folds match',folds==make_outer_splits(y,site,ids,5,42,True))
    for k,f in enumerate(folds):
        assert sorted(f['train']+f['test'])==list(range(502))
        for a,b in inner(k,np.array(f['train'])): assert sorted(np.r_[a,b])==sorted(f['train'])
    hold=set(pd.read_csv('data/raw/official_test_dx.csv',usecols=['ID']).ID)
    assert not hold.intersection(ids.astype(int))
    dev=d.loc[~d.index.isin(hold)]
    valid=dev[dev.DX.isin([0,1,2,3])&(dev.QC_Athena.eq(1)|dev.QC_Athena.isna())]
    ct=pd.crosstab(valid.Site,valid.DX.ne(0))
    keep=ct.index[ct.min(axis=1)>=10]
    eligible=valid[valid.Site.isin(keep)]
    assert set(eligible.index)==set(table[table.included].index)-hold
    print('4',len(d),len(dev),len(valid),len(eligible),ct.to_dict())
    runs=list(raw.rglob('snwmrda*_session_1_rest_*_aal_TCs.1D'))
    index={int(p.parent.name):p for p in runs if '_rest_1_' in p.name}
    eligible=eligible[eligible.QC_Athena.eq(1)]
    assert set(eligible.index)==set(int(p.stem) for p in Path('data/timeseries').glob('*.npy'))
    lens={i:len(np.load(f'data/timeseries/{i}.npy')) for i in eligible.index}
    assert {i for i,n in lens.items() if n>=100}==set(ids.astype(int))
    print('lengths',pd.Series(lens).value_counts().to_dict(),'extra runs',sum('_rest_1_' not in p.name and int(p.parent.name) in set(ids.astype(int)) for p in runs))
    cached=np.load('results_nested_grouped/connectivity.npz')['shrinkage']
    headers=set(); hashes=[]; flats=[]; maximal=0
    for i,sid in enumerate(ids):
        path=index[int(sid)]
        header,_,ts=parse(path.read_bytes())
        headers.add(tuple(header))
        assert np.array_equal(ts,np.load(f'data/timeseries/{sid}.npy'))
        a,flat=pearson_fc(ts)
        assert np.array_equal(a,fc[i]) and np.allclose(shrink(ts),cached[i],atol=1e-6)
        hashes.append(hashlib.sha256(ts.tobytes()).hexdigest())
        flats.append(flat)
    assert len(headers)==1 and len(next(iter(headers)))==116
    (dest/'atlas_order.json').write_text(json.dumps(next(iter(headers))))
    assert fc.shape==(502,116,116) and np.isfinite(fc).all() and np.allclose(fc,fc.transpose(0,2,1))
    assert np.all(np.diagonal(fc,axis1=1,axis2=2)==1) and np.max(abs(fc))<=1.000001
    x=upper_triangle(fc)
    print('5 unique timeseries, FC',len(set(hashes)),len(set(hashlib.sha256(r.tobytes()).hexdigest() for r in x)), 'min matrix SD',x.std(1).min(),'flat scans',sum(np.array(flats)>0))
    (dest/'dev_hashes.json').write_text(json.dumps(hashes))
    nodes,adj=build_graphs(fc,cfg['graph'])
    assert not np.diagonal(nodes,axis1=1,axis2=2).any() and not np.diagonal(adj,axis1=1,axis2=2).any()
    predictions=np.zeros_like(site)
    for k,f in enumerate(folds):
        a,b=f['train'],f['test']
        lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=42+k))
        predictions[b]=lr.fit(x[a],site[a]).predict(x[b])
    print('6 site accuracy',np.mean(predictions==site),'majority',max(np.bincount(site))/len(site))
    pd.crosstab(site,predictions).to_csv(dest/'site_classifier.csv')
    print('stages 1-6 checked')
if __name__=='__main__':
    with threadpool_limits(limits=1): audit()
