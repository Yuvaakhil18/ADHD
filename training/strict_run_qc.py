"""Sensitivity test: require local QC_Rest_1==1 for training only, keep all test IDs."""
from training.motion_pca import *
def main():
    table=pd.concat([pd.read_csv(p,encoding='latin1') for p in Path('data/raw/aal').glob('*/*phenotypic.csv')])
    table=table[table['ScanDir ID'].isin(ids.astype(int))].set_index('ScanDir ID').loc[ids.astype(int)]
    assert table.index.is_unique and np.array_equal(table.Site,site)
    good=table.QC_Rest_1.to_numpy()==1
    print('diagnosis disagreements',sum(table.DX.map({0:0,1:1,2:1,3:1}).to_numpy()!=y),flush=True)
    pd.DataFrame(dict(subject_id=ids,site=site,label=y,run_flag=table.QC_Rest_1.to_numpy(),included_train=good)).to_csv(root/'flags.csv',index=False)
    cov=np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)
    logs=spectral(cov,np.log)
    for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/'strict'/scheme
        dest.mkdir(parents=True,exist_ok=True)
        folds=json.loads(Path(folder,'splits.json').read_text())['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            tr=tr[good[tr]]
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            f['train']=tr.tolist()
            x,v=features(cov,logs,tr,te)
            clf=LogisticRegression(C=.0001,class_weight='balanced',solver='liblinear',random_state=45+10*k)
            output(dest,'strict',k,z,te,clf.fit(x,y[tr]).predict_proba(v)[:,1],dict(C=.0001,seed=45+10*k,ntrain=len(tr)))
        (dest/'splits.json').write_text(json.dumps(dict(outer=folds)))
        print(summarize(dest/'preds',dest/'tables')[['accuracy','roc_auc']])
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
