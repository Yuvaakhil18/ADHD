"""Fixed AAL probes: first-run dynamic variability and within-participant run averaging."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from training.paired_atlas import z,ids,data,digest,parse
from training.fc_probes import spectral,upper_triangle,output,summarize,check_no_leakage

def shrink(ts):
    ts=(ts-ts.mean(0))/(ts.std(0)+1e-8)
    c=LedoitWolf().fit(ts).covariance_
    d=np.sqrt(np.diag(c))
    return (c/np.outer(d,d)).astype('float32')

def prepare(mode,root):
    base=Path('data/raw/aal')
    manifest=json.loads(Path('results_atlas_exploratory/aal.json').read_text())
    qc={}
    if mode=='multi':
        for file in base.glob('*/*phenotypic.csv'):
            df=pd.read_csv(file,encoding='latin1')
            for _,r in df.iterrows():
                qc[file.parent.name,int(r.iloc[0])]=r
    values=[]; records=[]
    for sid in ids:
        ts=np.load(f'data/timeseries/{sid}.npy')
        assert len(ts)==manifest[sid]['frames'] and len(ts)>=100
        if mode=='dynamic':
            windows=[shrink(ts[i:i+50]) for i in range(0,len(ts)-49,10)]
            values.append(upper_triangle(np.stack(windows)).std(0))
            records.append(dict(subject_id=sid,windows=len(windows),frames=len(ts)))
        else:
            first=base/manifest[sid]['member']
            labels=first.open().readline().split()[2:]
            runs=[shrink(ts)]
            for path in sorted(first.parent.glob(first.name.replace('_rest_1_', '_rest_*_'))):
                num=int(path.name.split('_')[4])
                if num==1: continue
                row=qc[first.parent.parent.name,int(sid)]
                flag=row.get(f'QC_Rest_{num}',np.nan)
                lines=path.read_bytes()
                n=len(lines.splitlines())-1
                reason='included'
                if str(flag) not in ('1','1.0'): reason='QC failed or unknown'
                elif n<100: reason='short'
                else:
                    header,_,extra=parse(lines)
                    assert header==labels
                    if (extra.std(0)<1e-8).mean()>.05: reason='flat'
                    elif np.array_equal(ts,extra): reason='duplicate'
                    else: runs.append(shrink(extra))
                records.append(dict(subject_id=sid,run=num,frames=n,qc=flag,reason=reason))
            values.append(np.mean(runs,axis=0))
    pd.DataFrame(records).to_csv(root/'scans.csv',index=False)
    return np.stack(values).astype(float)

def main(mode):
    assert mode in ['dynamic','multi']
    root=Path('results_run_probes')/mode
    root.mkdir(parents=True,exist_ok=True)
    protocol=json.loads(Path('results_nested_grouped/protocol.json').read_text())
    assert digest(data)==protocol['data_sha256'] and ids.tolist()==protocol['subject_order']
    x=prepare(mode,root)
    assert np.isfinite(x).all()
    if mode=='multi': logs=spectral(x,np.log)
    for scheme,src in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/scheme
        dest.mkdir(exist_ok=True)
        split=Path(src,'splits.json').read_text()
        (dest/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(502))
            if scheme=='loso': assert set(z['site'][tr]).isdisjoint(z['site'][te])
            def standard(v): return StandardScaler().fit(v[tr]).transform(v)
            if mode=='multi':
                w=spectral(-.5*logs[tr].mean(0),np.exp)
                feats={'multi':standard(upper_triangle(spectral(w@x@w,np.log)))}
            else:
                static=Path('results_atlas_exploratory')/scheme
                assert (static/'splits.json').read_text()==split
                a=np.load(static/f'aal{k}.npy')
                b=standard(x)
                feats={'dynamic':b,'combined':np.column_stack([a,b])/np.sqrt(2)}
            for name,v in feats.items():
                seed=45+10*k
                clf=LogisticRegression(C=.0001,solver='liblinear',class_weight='balanced',random_state=seed)
                clf.fit(v[tr],z['y'][tr])
                p=clf.predict_proba(v[te])[:,1]
                output(dest,name,k,z,te,p,dict(seed=seed,C=.0001,threshold=.5,mode=name,
                    protocol='equal run mean, QC=1 and >=100 frames for extra runs' if mode=='multi' else '50 frames, step 10, edge SD; equal block weights for combined'))
            print(mode,scheme,k,flush=True)
        print(summarize(dest/'preds',dest/'tables')[['experiment','accuracy','roc_auc']])
if __name__=='__main__':
    with threadpool_limits(limits=1): main(sys.argv[1])
