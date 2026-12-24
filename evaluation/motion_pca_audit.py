from training.motion_pca import *
from visualizations.plots import curves,confusion
from scipy.stats import spearmanr
from scipy.stats import binomtest

def audit():
    rows=[]; sites=[];changes=[]
    frame=pd.read_csv(root/'frame_audit.csv',dtype={'subject_id':str}).set_index('subject_id').loc[ids]
    print('removed, affected, fallback',frame.removed.sum(),(frame.removed>0).sum(),frame.fallback.sum())
    source=pd.read_csv(root/'kki_source.csv',dtype={'subject_id':str}).set_index('subject_id').loc[ids[kk]]
    for c in ['translation','rotation']:
        print(c,'vs flagged fraction',spearmanr(source[c],(frame.flagged/frame.frames).to_numpy()[kk]))
    for scheme,src in [('grouped','results_real'),('loso','results_loso')]:
        folds=json.loads(Path(src,'splits.json').read_text())['outer']
        check_no_leakage(folds,ids)
        for name in ['tangent','pca','strict','spikes','within_site']+(['kki'] if scheme=='grouped' else []):
            dest=(Path('results_fc_probes') if name=='tangent' else root)/name/scheme
            p=np.full(len(ids),np.nan)
            for k,f in enumerate(folds):
                path=dest/'preds'/name/f'fold{k}.csv'
                te=f['test']
                assert np.isnan(p[te]).all()
                p[te]=aligned(path,te)
                meta=json.loads(path.with_suffix('.json').read_text())
                if name=='pca':
                    assert sorted(i for pair in meta['inner'] for i in pair['val'])==sorted(f['train'])
                    assert meta['grid'][np.argmax(np.mean(meta['inner_auc'],0))]==meta['chosen']
                rows.append(dict(scheme=scheme,model=name,fold=k,n=len(te),components=meta.get('chosen'),**compute_metrics(y[te],p[te])))
            assert np.isfinite(p).all()
            correct=(p>=.5)==y
            if name=='tangent': control=correct
            else:
                plus=sum(correct&~control); minus=sum(control&~correct)
                changes.append(dict(scheme=scheme,model=name,fixed=plus,lost=minus,paired_p=binomtest(plus,plus+minus).pvalue if plus+minus else 1))
                figs=dest/'figures'
                figs.mkdir(exist_ok=True)
                curves(dest/'preds',[name],figs)
                confusion(dest/'preds',name,figs)
            for s in np.unique(site):
                m=site==s
                sites.append(dict(scheme=scheme,model=name,site=s,**compute_metrics(y[m],p[m])))
            if scheme=='grouped': source[name]=p[kk]
    source.to_csv(root/'kki_predictions.csv')
    for key,records in [('verified',rows),('sites',sites),('changes',changes)]:
        pd.DataFrame(records).to_csv(root/f'{key}.csv',index=False)
    print(pd.DataFrame(rows).groupby(['scheme','model'])[['accuracy','balanced_accuracy','recall_sensitivity','specificity','roc_auc']].mean().round(4).to_string())
    print(pd.DataFrame(sites).query('site==3')[['scheme','model','tn','fp','fn','tp','roc_auc']].to_string(index=False))
    print(pd.DataFrame(changes).to_string(index=False))
    print('PCA', [r['components'] for r in rows if r['model']=='pca'])
if __name__=='__main__': audit()

