"""Balance diagnoses within each training site, preserving site sample sizes."""
from training.motion_pca import *
def main():
    for scheme,src in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/'within_site'/scheme
        dest.mkdir(parents=True,exist_ok=True)
        split=Path(src,'splits.json').read_text()
        (dest/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            ref=Path('results_atlas_exploratory')/scheme
            assert json.loads((ref/'splits.json').read_text())['outer']==folds
            x=np.load(ref/f'aal{k}.npy').astype(float)
            seed=45+10*k
            clf=LogisticRegression(C=.0001,class_weight='balanced',solver='liblinear',random_state=seed)
            p=clf.fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
            assert np.allclose(p,aligned(ref/'preds/aal'/f'fold{k}.csv',te),atol=1e-6)
            weights=np.ones(len(tr))
            counts={}
            for s in np.unique(site[tr]):
                mask=site[tr]==s
                n=np.bincount(y[tr][mask],minlength=2)
                assert min(n)>0
                weights[mask]=n.sum()/(2*n[y[tr][mask]])
                counts[str(s)]=n.tolist()
            assert np.isclose(weights.sum(),len(tr))
            model=LogisticRegression(C=.0001,solver='liblinear',random_state=seed)
            p=model.fit(x[tr],y[tr],sample_weight=weights).predict_proba(x[te])[:,1]
            output(dest,'within_site',k,z,te,p,dict(seed=seed,training_counts=counts,C=.0001))
        summarize(dest/'preds',dest/'tables')
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
