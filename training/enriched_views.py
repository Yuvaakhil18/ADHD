"""Development only. Prepare original regional features or training-only perturbed views."""
from pathlib import Path
import json,sys
import numpy as np
from threadpoolctl import threadpool_limits
from training.paired_atlas import ids,z,data,digest
from training.splits import check_no_leakage
from connectivity.compute_fc import pearson_fc
root=Path('results_enriched')
tr_seconds={1:2.,3:2.5,4:1.96,5:2.}
columns=['skew','excess_kurtosis','lag1','diff_rms','relative_low','relative_mid','relative_high','spectral_entropy','spectral_centroid']

def descriptors(ts,tr):
    x=ts.astype(float)
    x=(x-x.mean(0))/np.maximum(x.std(0),1e-8)
    power=np.abs(np.fft.rfft(x*np.hanning(len(x))[:,None],axis=0))**2
    freq=np.fft.rfftfreq(len(x),tr)
    mask=(freq>=.01)&(freq<=.1)
    f=freq[mask]
    p=power[mask]/np.maximum(power[mask].sum(0),1e-12)
    v=np.column_stack([(x**3).mean(0),(x**4).mean(0)-3,(x[1:]*x[:-1]).mean(0),
        np.sqrt((np.diff(x,axis=0)**2).mean(0)),p[f<.027].sum(0),
        p[(f>=.027)&(f<.073)].sum(0),p[f>=.073].sum(0),
        -(p*np.log(p+1e-15)).sum(0)/np.log(len(f)),f@p])
    assert v.shape==(116,len(columns)) and np.isfinite(v).all()
    return v.astype('float32')

def splits():
    for scheme,src in [('grouped','results_real'),('loso','results_loso')]:
        folds=json.loads(Path(src,'splits.json').read_text())['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            train,test=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[train,test])==list(range(502))
            if scheme=='loso': assert set(z['site'][train]).isdisjoint(z['site'][test])
            yield scheme,k,train,test

def prepare(mode):
    proto=json.loads(Path('results_nested_grouped/protocol.json').read_text())
    assert digest(data)==proto['data_sha256'] and ids.tolist()==proto['subject_order'] and len(set(ids))==502
    root.mkdir(exist_ok=True)
    ts=[np.load(f'data/timeseries/{s}.npy') for s in ids]
    if mode=='features':
        for i,x in enumerate(ts): assert np.allclose(pearson_fc(x)[0],z['fc'][i],atol=1e-5)
        v=np.stack([descriptors(x,tr_seconds[int(z['site'][i])]) for i,x in enumerate(ts)])
        np.savez(root/'nodes.npz',ids=ids,v=v)
        (root/'protocol.json').write_text(json.dumps(dict(columns=columns,tr_seconds=tr_seconds,sha256=proto['data_sha256'],
            spectral='Hann periodogram 0.01-0.10 Hz, boundaries .027, .073 Hz',
            augmentation='random contiguous 90% crop plus independent Gaussian noise SD 0.05 times per-region SD, one view per training ID per fold, epochs 2 and 4 only'),indent=2))
        print(v.shape)
        return
    assert mode=='augment'
    for scheme,k,train,test in splits():
        rng=np.random.default_rng(900+k)
        fc=[];extra=[]
        for i in train:
            x=ts[i]
            n=round(.9*len(x))
            start=rng.integers(len(x)-n+1)
            crop=x[start:start+n]
            view=crop+rng.normal(size=crop.shape)*.05*crop.std(0)
            fc.append(pearson_fc(view)[0])
            extra.append(descriptors(view,tr_seconds[int(z['site'][i])]))
        np.savez(root/f'{scheme}{k}.npz',ids=ids[train],fc=np.stack(fc),v=np.stack(extra))
        print(scheme,k,len(train),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1): prepare(sys.argv[1])
