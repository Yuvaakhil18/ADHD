"""Fixed age/sex experiments. Run demo and fusion, then audit."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from training.paired_atlas import z,ids,data,digest
from training.fc_probes import spectral,upper_triangle,check_no_leakage,output,summarize
from training.atlas_fusion import aligned
from evaluation.metrics import compute_metrics

root=Path('results_age_sex')
y,site=z['y'],z['site']
def load_demo():
    d=pd.read_csv('data/raw/phenotypic/adhd200_preprocessed_phenotypics.tsv',sep='\t',dtype=str)
    d.index=d['ScanDir ID'].astype(int)
    d=d.loc[ids.astype(int)]
    assert d.index.is_unique and len(d)==len(set(ids))==502
    a=d[['Age','Gender']].astype(float).to_numpy()
    assert np.isfinite(a[:,0]).all() and set(a[np.isfinite(a[:,1]),1])=={0,1}
    assert np.array_equal(d.Site.astype(int),site)
    assert np.array_equal(d.DX.astype(float)>0,y)
    tab=pd.read_csv('data/subjects_real.csv',dtype={'subject_id':str}).set_index('subject_id').loc[ids]
    assert np.allclose(a,tab[['age','sex']],equal_nan=True)
    return a

def run(mode):
    assert mode in ('demo','fusion','audit')
    a=load_demo()
    src=Path('results_nested_grouped')
    proto=json.loads((src/'protocol.json').read_text())
    assert proto['subject_order']==ids.tolist() and proto['data_sha256']==digest(data)
    if mode=='fusion':
        cov=np.load(src/'connectivity.npz')['shrinkage'].astype(float)
        logs=spectral(cov,np.log)
    rows=[]
    for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/scheme
        dest.mkdir(parents=True,exist_ok=True)
        split=Path(folder,'splits.json').read_text()
        if mode=='demo': (dest/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(502))
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            vals=a.copy()
            fill=int(np.nanmean(vals[tr,1])>.5)
            vals[np.isnan(vals[:,1]),1]=fill
            v=StandardScaler().fit(vals[tr]).transform(vals)
            seed=45+10*k
            def predict(x,C):
                model=LogisticRegression(solver='liblinear',class_weight='balanced',C=C,random_state=seed)
                model.fit(x[tr],y[tr])
                return model.predict_proba(x[te])[:,1]
            def save(name,p,**kw):
                output(dest,name,k,z,te,p,dict(seed=seed,threshold=.5,training_sex_mode=fill,**kw))
            def saved(name): return aligned(dest/'preds'/name/f'fold{k}.csv',te)
            if mode=='demo':
                for name,col in [('age',[0]),('sex',[1]),('demo',[0,1])]:
                    save(name,predict(v[:,col],1.),C=1.,columns=col)
            elif mode=='fusion':
                w=spectral(-.5*logs[tr].mean(0),np.exp)
                x=upper_triangle(spectral(w@cov@w,np.log))
                x=StandardScaler().fit(x[tr]).transform(x)
                p=predict(x,.0001)
                ref=aligned(Path('results_fc_probes/tangent')/scheme/'preds/tangent'/f'fold{k}.csv',te)
                assert np.allclose(p,ref,atol=1e-6)
                save('imaging',p,C=.0001)
                # Match standalone L2 penalties for both blocks (C_demo/C_FC)^0.5.
                save('fusion',predict(np.column_stack([x,100*v]),.0001),C=.0001,demo_scale=100)
            else:
                assert split==(dest/'splits.json').read_text()
                save('mean',(saved('demo')+saved('imaging'))/2,weights=[.5,.5])
                for name in ['age','sex','demo','imaging','fusion','mean']:
                    p=saved(name)
                    rows.append(dict(scheme=scheme,model=name,fold=k,n=len(te),site=site[te[0]] if scheme=='loso' else 'mixed',**compute_metrics(y[te],p)))
        if mode=='audit':
            from visualizations.plots import confusion,curves
            stats=summarize(dest/'preds',dest/'tables')
            print(scheme,stats[['experiment','accuracy','balanced_accuracy','recall_sensitivity','specificity','roc_auc']].to_string(index=False))
            figs=dest/'figures'
            figs.mkdir(exist_ok=True)
            curves(dest/'preds',['demo','imaging','fusion','mean'],figs)
            for name in stats.experiment:
                (figs/name).mkdir(exist_ok=True)
                confusion(dest/'preds',name,figs/name)
        print(mode,scheme,'complete',flush=True)
    if rows: pd.DataFrame(rows).to_csv(root/'verified.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1): run(sys.argv[1])
