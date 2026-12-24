"""Fetch only public FreeSurfer region summaries for development IDs. No test records."""
from pathlib import Path
import http.client,threading,time,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from collections import Counter

base='/fcp-indi/data/Projects/ADHD200/surfaces/freesurfer/5.3/'
files=('aseg.stats','lh.aparc.stats','rh.aparc.stats')
cache=Path('data/raw/fs53_stats')
state=threading.local()

def fetch(task):
    sid,name=task
    target=cache/sid/name
    if target.is_file(): return 200
    for attempt in range(3):
        try:
            if getattr(state,'conn',None) is None:
                state.conn=http.client.HTTPSConnection('s3.amazonaws.com',timeout=25)
            state.conn.request('GET',base+sid+'/stats/'+name)
            res=state.conn.getresponse()
            raw=res.read()
            if res.status==200:
                if b'# ColHeaders' not in raw or len(raw)>200000: return 'bad_format'
                target.parent.mkdir(exist_ok=True,parents=True)
                target.write_bytes(raw)
                return 200
            if res.status in (403,404): return res.status
            err=res.status
        except OSError as e:
            err=type(e).__name__
        if getattr(state,'conn',None): state.conn.close()
        state.conn=None
        time.sleep(attempt+1)
    return err

if __name__=='__main__':
    ids=np.load('data/fc_dataset.npz',allow_pickle=True)['subject_id'].astype(str)
    assert len(set(ids))==len(ids)==502 and all(s.isdecimal() and len(s)<=7 for s in ids)
    tasks=[(sid.zfill(7),name) for sid in ids for name in files]
    counts=Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,status in enumerate(pool.map(fetch,tasks),1):
            counts[status]+=1
            if i%150==0 or i==len(tasks): print(i,counts,flush=True)
