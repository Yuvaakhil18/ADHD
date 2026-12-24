"""Paired site weighting experiment. Equal total weight per training site and diagnosis."""
from training.crossfit_ensemble import *
from evaluation.metrics import compute_metrics

def run():
    rows=[]
    for scheme,split in [('grouped','results_real'),('loso','results_loso')]:
        root=Path('results_site_weights')/scheme
        root.mkdir(parents=True,exist_ok=True)
        folds=json.loads(Path(split,'splits.json').read_text())['outer']
        check_no_leakage(folds,ids)
        site=z['site']
        x=upper_triangle(z['fc'])
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            scaler=StandardScaler().fit(x[tr])
            for name,groups in [('control',y[tr,None]),('balanced_sites',np.c_[site[tr],y[tr]])]:
                unique,index,count=np.unique(groups,axis=0,return_inverse=True,return_counts=True)
                assert len(unique)==(2 if name=='control' else 2*len(set(site[tr])))
                w=len(tr)/(len(unique)*count[index.ravel()])
                clf=LogisticRegression(C=.0001,solver='liblinear',random_state=45+10*k)
                clf.fit(scaler.transform(x[tr]),y[tr],sample_weight=w)
                p=clf.predict_proba(scaler.transform(x[te]))[:,1]
                output(root,name,k,z,te,p,dict(groups=unique.tolist(),counts=count.tolist()))
                rows.append(dict(scheme=scheme,fold=k,model=name,**compute_metrics(y[te],p)))
        summarize(root/'preds',root/'tables')
    d=pd.DataFrame(rows)
    d.to_csv('results_site_weights/paired.csv',index=False)
    print(d.groupby(['scheme','model'])[['accuracy','balanced_accuracy','roc_auc','recall_sensitivity']].mean().to_string())
if __name__=='__main__':
    with threadpool_limits(limits=1): run()
