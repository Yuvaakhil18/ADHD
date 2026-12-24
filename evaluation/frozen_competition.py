"""Freeze two existing recipes on development data. Predict first, score separately."""
import json,tarfile,re,hashlib,sys
from pathlib import Path
import pandas as pd,numpy as np,torch
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from training.long_enriched import base,refit,seeds
from training.enriched_views import descriptors,tr_seconds
from training.paired_atlas import parse,digest,data
from training.run_probes import shrink
from training.fc_probes import spectral,upper_triangle
from connectivity.compute_fc import pearson_fc
from training.trainer import predict
from evaluation.metrics import compute_metrics
from evaluation.development_checks import dest,z,y,ids,fc,site
root=dest/'independent'
archive=Path('data/raw/ADHD200_AAL_TCs_TestRelease.tar')
key=Path('data/raw/official_test_dx.csv')
def lock():
    root.mkdir(exist_ok=False)
    assert len(set(ids))==502 and set(ids.astype(int)).isdisjoint(pd.read_csv(key,usecols=['ID']).ID)
    spec=dict(primary='tangent',secondary='enriched',threshold=.5,seed=45,seeds=seeds,epochs=4,C=.0001,
        graph=base.cfg['graph'],model=base.cfg['model'],sites=sorted(map(int,np.unique(site))),
        input_sha=digest(data),archive_sha=digest(archive),script_sha=digest(Path(__file__)),
        eligibility='No permission flag, development-eligible sites, Athena QC 1, first session snwmrda rest 1, >=100 frames, finite 116 AAL columns, <=5% flat, scorable dx. No threshold changes.')
    (root/'protocol.json').write_text(json.dumps(spec,indent=2))
    cov=np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)
    w=spectral(-.5*spectral(cov,np.log).mean(0),np.exp)
    t=upper_triangle(spectral(w@cov@w,np.log))
    sc=StandardScaler().fit(t)
    lr=LogisticRegression(C=.0001,solver='liblinear',class_weight='balanced',random_state=45).fit(sc.transform(t),y)
    nodes,adj=base.build_graphs(fc,spec['graph'])
    fs=base.FeatureScaler().fit(nodes)
    saved=np.load('results_enriched/nodes.npz')
    assert np.array_equal(saved['ids'],ids)
    v=saved['v']
    mu=v.mean((0,1));sd=v.std((0,1)).clip(min=1e-6)
    x=np.concatenate([fs.transform(nodes),(v-mu)/sd],axis=-1)
    np.savez(root/'fit.npz',w=w,m=sc.mean_,s=sc.scale_,coef=lr.coef_,bias=lr.intercept_,mean=fs.mean_,std=fs.std_,mu=mu,sd=sd)
    for seed in seeds:
        base.seed_all(seed)
        model=base.build_model('gt_full',125,spec['model'])
        base.seed_all(seed+100)
        weights=refit(model,x,adj,y,seed,4)[4]
        torch.save(weights,root/f'{seed}.pt')
        print('refit',seed,flush=True)
    files=[root/'protocol.json',root/'fit.npz']+list(root.glob('*.pt'))
    (root/'freeze.json').write_text(json.dumps({p.name:digest(p) for p in files},indent=2))

def infer():
    assert not (root/'predictions.csv').exists()
    for name,h in json.loads((root/'freeze.json').read_text()).items(): assert digest(root/name)==h
    spec=json.loads((root/'protocol.json').read_text())
    assert digest(Path(__file__))==spec['script_sha'] and digest(archive)==spec['archive_sha']
    # Only ID, permission, acquisition site and quality data enter prediction.
    m=pd.read_csv(key,usecols=['ID','Site','Disclaimer'],encoding='latin1').set_index('ID')
    assert m.index.is_unique and set(ids.astype(int)).isdisjoint(m.index)
    q=pd.read_csv('data/raw/phenotypic/adhd200_preprocessed_phenotypics.tsv',sep='\t',usecols=['ScanDir ID','QC_Athena','Site']).set_index('ScanDir ID')
    hashes=set(json.loads((dest/'dev_hashes.json').read_text()))
    header=json.loads((dest/'atlas_order.json').read_text())
    scans=[];log=[]
    with tarfile.open(archive) as tar:
        for member in tar:
            match=re.search(r'/snwmrda(\d+)_session_1_rest_1_aal_TCs\.1D$',member.name)
            if not match: continue
            sid=int(match[1]);loc=int(m.loc[sid,'Site'])
            if pd.notna(m.loc[sid,'Disclaimer']): reason='permission'
            elif loc not in spec['sites']: reason='outside development sites'
            elif q.loc[sid,'QC_Athena']!=1: reason='QC'
            else:
                assert q.loc[sid,'Site']==loc
                raw=tar.extractfile(member).read()
                h,_,ts=parse(raw)
                assert h==header and ts.shape[1]==116
                sig=hashlib.sha256(ts.tobytes()).hexdigest()
                assert sig not in hashes
                hashes.add(sig)
                matrix,flat=pearson_fc(ts)
                reason='flat' if flat>.05 else 'included'
                if reason=='included': scans.append((sid,loc,matrix,shrink(ts),descriptors(ts,tr_seconds[loc])))
            log.append((sid,loc,reason))
    assert len(log)==len(m)==len(set(r[0] for r in log)) and set(m.index)=={r[0] for r in log}
    audit=pd.DataFrame(log,columns=['id','site','reason'])
    audit.to_csv(root/'eligibility.csv',index=False)
    print(audit.groupby(['site','reason']).size())
    sid,loc,f,c,v=map(np.stack,zip(*scans))
    params=np.load(root/'fit.npz')
    w=params['w']
    t=upper_triangle(spectral(w@c.astype(float)@w,np.log))
    primary=expit(((t-params['m'])/params['s'])@params['coef'][0]+params['bias'][0])
    nodes,adj=base.build_graphs(f,spec['graph'])
    x=np.concatenate([(nodes-params['mean'].item())/params['std'].item(),(v-params['mu'])/params['sd']],axis=-1)
    ps=[]
    for seed in spec['seeds']:
        net=base.build_model('gt_full',125,spec['model'])
        net.load_state_dict(torch.load(root/f'{seed}.pt',weights_only=True,map_location='cpu'))
        ps.append(predict(net,x,adj,'cpu')[0])
    rows=[]
    for name,p in [('tangent',primary),('enriched',np.mean(ps,0)),('majority',np.full(len(sid),y.mean()))]:
        assert np.isfinite(p).all()
        rows.append(pd.DataFrame(dict(model=name,subject_id=sid,site=loc,p_adhd=p,p_healthy_control=1-p,predicted_class=(p>=.5).astype(int))))
    path=root/'predictions.csv'
    pd.concat(rows).to_csv(path,index=False,mode='x')
    (root/'predictions.sha256').write_text(digest(path))

def score():
    path=root/'predictions.csv'
    assert digest(path)==(root/'predictions.sha256').read_text()
    p=pd.read_csv(path)
    labels=pd.read_csv(key,encoding='latin1',dtype={'DX':str}).set_index('ID')
    rows=[]
    for name,d in p.groupby('model'):
        f=labels.loc[d.subject_id]
        assert f.Disclaimer.isna().all() and np.array_equal(d.site,f.Site)
        assert d.subject_id.is_unique and np.allclose(d.p_adhd+d.p_healthy_control,1)
        assert np.array_equal(d.predicted_class,d.p_adhd>=.5)
        target=f.DX.map({'0':0,'1':1,'2':1,'3':1})
        assert target.notna().all()
        for loc in ['all']+sorted(d.site.unique().tolist()):
            ix=np.ones(len(d),bool) if loc=='all' else d.site.values==loc
            rows.append(dict(model=name,site=loc,n=ix.sum(),**compute_metrics(target.values[ix],d.p_adhd.values[ix])))
    r=pd.DataFrame(rows)
    r.to_csv(root/'metrics.csv',index=False,mode='x')
    print(r[['model','site','n','accuracy','tn','fp','fn','tp','recall_sensitivity','specificity','roc_auc','brier','ece']].round(4).to_string(index=False))

if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): {'lock':lock,'infer':infer,'score':score}[sys.argv[1]]()
