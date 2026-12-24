"""Inventory only. Never read test BOLD values or join diagnosis values to predictions."""
from pathlib import Path
import tarfile, re, json
import pandas as pd
import numpy as np
from collections import Counter
root=Path('results_holdout_audit')
root.mkdir(exist_ok=True)
key=pd.read_csv('data/raw/official_test_dx.csv',encoding='latin1',dtype=str)
assert key.ID.is_unique
blocked=set(key.loc[key.Disclaimer.notna(),'ID'].astype(int))
key=key[key.Disclaimer.isna()].copy()
key.index=key.ID.astype(int)
with tarfile.open('data/raw/ADHD200_AAL_TCs_TestRelease.tar') as t:
    members={}
    for n in t.getnames():
        m=re.search(r'/snwmrda(\d+)_session_1_rest_1_aal_TCs\.1D$',n)
        if not m: continue
        sid=int(m[1])
        assert sid not in members
        members[sid]=n
    print('unique files',len(members),'flagged metadata',len(blocked),'key missing archive',len(set(key.index)-members.keys()))
    first=next(Path('data/raw/aal/KKI').rglob('snwmrda*_session_1_rest_1_aal_TCs.1D')).open('rb').readline().split()
    frames={}
    for sid in set(key.index)&members.keys():
        with t.extractfile(members[sid]) as stream:
            assert stream.readline().split()==first
            frames[sid]=sum(1 for line in stream if line.strip())
key['frames']=pd.Series(frames)
key['dx_available']=key.DX.isin(['0','1','2','3'])
key['archive']=key.frames.notna()
table=pd.read_csv('data/subjects_real.csv').set_index('subject_id')
key['local_table']=key.index.isin(table.index)
key['local_qc']=key.index.isin(table.index[table.included])
key['eligible100']=key.local_qc & key.dx_available & (key.frames>=100)
key['eligible70']=key.local_qc & key.dx_available & (key.frames>=70)
for name,values in [('base',np.load('data/fc_dataset.npz',allow_pickle=True)['subject_id']),('expanded',pd.read_csv('results_expansion/cohort.csv').subject_id),('timeseries',[p.stem for p in Path('data/timeseries').glob('*.npy')])]:
    s=set(map(int,values))
    print(name,len(s),'overlap with archive',len(s & members.keys()),'overlap flagged',len(s&blocked))
    key[name]=key.index.isin(s)
fields=['archive','dx_available','local_table','local_qc','eligible100','eligible70','base','expanded','timeseries']
report=key.groupby('Site')[fields].sum()
print(report.to_string())
print(report.sum())
report.to_csv(root/'inventory.csv')
print('lengths',Counter(frames.values()))
