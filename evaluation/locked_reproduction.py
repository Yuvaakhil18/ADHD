"""Recompute per-fold, site and calibration results, without writing to original folders."""
from evaluation.development_checks import *
from training.atlas_fusion import aligned
from training.fc_probes import spectral
from training.run_cv import run_sklearn
from models.factory import build_model,GT_VARIANTS
from training.trainer import predict
from graphs.graph_utils import FeatureScaler
from training.long_enriched import refit,base,seeds
import torch,sys
from sklearn.calibration import calibration_curve

paths={p.name:p for p in (real/'preds').iterdir() if p.is_dir()}
paths.update(tangent=Path('results_fc_probes/tangent/grouped/preds/tangent'),enriched=Path('results_long_enriched/grouped/average/preds/scratch_four'))
def scores():
    rows=[]; bins=[]
    rep=pd.read_csv(real/'tables/per_fold_metrics.csv').set_index(['experiment','fold'])
    diff=[]
    for name,folder in paths.items():
        p=np.full(len(ids),np.nan)
        for k,f in enumerate(folds):
            te=f['test']
            p[te]=aligned(folder/f'fold{k}.csv',te)
            m=compute_metrics(y[te],p[te])
            if (name,f'fold{k}') in rep.index:
                diff.append(max(abs(rep.loc[(name,f'fold{k}'),key]-v) for key,v in m.items()))
            rows.append(dict(model=name,scope='fold',group=k,**m))
        assert np.isfinite(p).all()
        rows.append(dict(model=name,scope='pooled',group='all',**compute_metrics(y,p)))
        for s in np.unique(site):
            ix=site==s
            rows.append(dict(model=name,scope='site',group=s,**compute_metrics(y[ix],p[ix])))
        for n in range(10):
            ix=np.minimum((p*10).astype(int),9)==n
            if ix.any(): bins.append(dict(model=name,bin=n,n=ix.sum(),mean_prediction=p[ix].mean(),observed=y[ix].mean()))
    print('metric rows and maximum delta',len(diff),max(diff))
    df=pd.DataFrame(rows)
    df.to_csv(dest/'breakdown.csv',index=False)
    pd.DataFrame(bins).to_csv(dest/'calibration.csv',index=False)
    print(df.query("scope=='pooled' and model in ['gt_full','enriched','tangent','gt_nocls']")[['model','accuracy','tn','fp','fn','tp','roc_auc','brier','ece']].round(4).to_string(index=False))
    print(df.query("scope=='site' and model in ['gt_full','enriched','tangent']")[['model','group','accuracy','recall_sensitivity','specificity','roc_auc']].round(3).to_string(index=False))

def reproduce(which):
    rows=[]
    cov=np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)
    logs=spectral(cov,np.log)
    for k,f in enumerate(folds):
        tr,te=np.array(f['train']),np.array(f['test'])
        for name,folder in paths.items():
            classical=name in ('logreg','mlp','svm','tangent')
            if which!=('classic' if classical else 'enriched' if name=='enriched' else 'replay'): continue
            path=folder/f'fold{k}.csv'
            original=aligned(path,te)
            if name=='tangent':
                w=spectral(-.5*logs[tr].mean(0),np.exp)
                x=upper_triangle(spectral(w@cov@w,np.log))
                p=make_pipeline(StandardScaler(),LogisticRegression(C=.0001,solver='liblinear',class_weight='balanced',random_state=45+10*k)).fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
            elif classical:
                p,_=run_sklearn(name,fc,y,tr,te,inner(k,tr),cfg,42+k)
            else:
                kind=GT_VARIANTS[name][3] if name in GT_VARIANTS else 'profile'
                x,a=build_graphs(fc,cfg['graph'],kind)
                if kind!='identity': x=FeatureScaler().fit(x[tr]).transform(x)
                if name=='enriched':
                    v=np.load('results_enriched/nodes.npz')['v']
                    x=np.concatenate([x,(v-v[tr].mean((0,1)))/v[tr].std((0,1)).clip(min=1e-6)],axis=-1)
                    ps=[]
                    for s in seeds:
                        seed=s+10*k
                        base.seed_all(seed)
                        model=build_model('gt_full',125,base.cfg['model'])
                        base.seed_all(seed+100)
                        model.load_state_dict(refit(model,x[tr],a[tr],y[tr],seed,4)[4])
                        ps.append(predict(model,x[te],a[te],'cpu')[0])
                    p=np.mean(ps,0)
                else:
                    m=json.loads(path.with_suffix('.json').read_text())
                    model=build_model(name,116,cfg['model'],d=m['best']['d'])
                    model.load_state_dict(torch.load(f'checkpoints_real/{name}_fold{k}.pt',map_location='cpu',weights_only=True))
                    p=predict(model,x[te],a[te],'cpu')[0]
            rows.append(dict(model=name,fold=k,error=max(abs(original-p)),class_changes=sum((p>=.5)!=(original>=.5)),**compute_metrics(y[te],p)))
        print(which,k,flush=True)
        pd.DataFrame(rows).to_csv(dest/f'{which}.csv',index=False)
    print(pd.DataFrame(rows).groupby('model')[['error','class_changes']].max())
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if sys.argv[1]=='scores': scores()
        else: reproduce(sys.argv[1])
