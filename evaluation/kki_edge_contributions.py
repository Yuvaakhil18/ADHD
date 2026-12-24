"""Decompose held-out logits of matched development participants."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from evaluation.development_checks import ids,site,y,folds,dest
from training.motion_pca import spectral,features
scores=pd.read_csv(dest/'nested_threshold_predictions.csv').set_index('subject_id')
index=pd.Index(ids.astype(int))
eligible=index.isin(scores.index)
assert json.load(open('results_nested_grouped/protocol.json'))['subject_order']==ids.tolist()
cov=np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)
terms=np.full((len(ids),6670),np.nan)
bias=np.full(len(ids),np.nan)
with threadpool_limits(limits=1):
    logs=spectral(cov,np.log)
    for fold in folds:
        a,b=[np.array(fold[k])[eligible[fold[k]]] for k in ['train','test']]
        assert set(ids[a]).isdisjoint(ids[b])
        train,test=features(cov,logs,a,b)
        model=LogisticRegression(C=1,solver='lbfgs',class_weight='balanced',max_iter=1000).fit(.01*train,y[a])
        terms[b]=.01*test*model.coef_[0]
        bias[b]=model.intercept_[0]
        assert np.allclose(expit(bias[b]+terms[b].sum(1)),scores.loc[index[b]].p_adhd,atol=1e-9,rtol=0)
pairs=pd.read_csv(dest/'kki_rotation_length_pairs.csv').query('caliper==0.25')
def differences(cases,controls):
    return terms[cases]-terms[controls]
left=index.get_indexer(pairs.case_id)
right=index.get_indexer(pairs.control_id)
assert min(left.min(),right.min())>=0
delta=differences(left,right)
headers=json.load(open(dest/'atlas_order.json'))
i,j=np.triu_indices(len(headers),1)
table=pd.DataFrame(dict(edge=[headers[a][5:]+'-'+headers[b][5:] for a,b in zip(i,j)],KKI=delta.mean(0),negative_pairs=(delta<0).sum(0)))
# Apply same eligibility and one-to-one matching rule at comparison sites.
from pathlib import Path
for loc,name,files in [(1,'Peking',['Peking_1','Peking_2','Peking_3']),(4,'NeuroIMAGE',['NeuroIMAGE']),(5,'NYU',['NYU'])]:
    motion=pd.concat([pd.read_csv(Path('data/raw')/(f+'_motion.csv'),skipinitialspace=True) for f in files])
    motion['id']=motion.File.str.extract(r'^rp_(\d+)_session_1_rest_1\.1D$')[0]
    motion=motion.dropna(subset=['id']).assign(id=lambda d:d.id.astype(int)).set_index('id',verify_integrity=True)
    a,b=[np.flatnonzero(eligible&(site==loc)&(y==label)) for label in [1,0]]
    frames=lambda indices: np.array([len(np.load(f'data/timeseries/{ids[k]}.npy',mmap_mode='r')) for k in indices])
    distance=np.abs(motion.loc[index[a],'Max Rotation (degree)'].to_numpy()[:,None]-motion.loc[index[b],'Max Rotation (degree)'].to_numpy())
    ok=(frames(a)[:,None]==frames(b))&(distance<=.25+1e-12)
    cost=np.column_stack([np.where(ok,distance,200.),np.full((len(a),len(a)),100.)])
    r,c=linear_sum_assignment(cost)
    keep=c<len(b)
    table[name]=differences(a[r[keep]],b[c[keep]]).mean(0)
    print(name,keep.sum())
table=table.sort_values('KKI')
table.to_csv(dest/'kki_edge_contributions.csv',index=False)
print(table.head().to_string(index=False))
print('mean edge sum, intercept, top five',delta.sum(1).mean(),(bias[left]-bias[right]).mean(),table.KKI.head().sum())
