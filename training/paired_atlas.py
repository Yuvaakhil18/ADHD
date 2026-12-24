"""Athena paired scans. Only read matching .1D members, never extract archive paths."""
import hashlib, json, tarfile, sys
from pathlib import Path
import numpy as np
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

root=Path('results_atlas_exploratory')
root.mkdir(exist_ok=True)
archive=Path('data/raw/ADHD200_CC200_TCs_filtfix.tar.gz')
data=Path('data/fc_dataset.npz')
z=dict(np.load(data,allow_pickle=True))
ids=z['subject_id'].astype(str)
assert len(set(ids))==len(ids)==502
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def parse(raw):
    lines=[line.split() for line in raw.splitlines() if line.strip()]
    header=[v.decode() for v in lines[0][2:]]
    assert len(set(header))==len(header)
    times=hashlib.sha256(b'\n'.join(b' '.join(row[:2]) for row in lines[1:])).hexdigest()
    ts=np.array([row[2:] for row in lines[1:]],dtype=np.float32)
    assert ts.shape[1]==len(header) and len(ts)>=100 and np.isfinite(ts).all()
    return header,times,ts

def prepare(mode):
    if mode=='aal':
        files={p.name:p for p in Path('data/raw/aal').rglob('snwmrda*_session_1_rest_1_aal_TCs.1D')}
        manifest={}
        for sid in ids:
            p=files[f'snwmrda{sid.zfill(7)}_session_1_rest_1_aal_TCs.1D']
            header,times,ts=parse(p.read_bytes())
            assert len(header)==116 and np.array_equal(ts,np.load(f'data/timeseries/{sid}.npy')),sid
            manifest[sid]=dict(member=p.relative_to('data/raw/aal').as_posix(),frames=len(ts),times=times)
        (root/'aal.json').write_text(json.dumps(manifest,indent=2))
        print('AAL confirmed',len(manifest))
        return
    assert mode=='cc200' and archive.stat().st_size==287773725
    manifest=json.loads((root/'aal.json').read_text())
    wanted={v['member'].replace('_aal_TCs','_cc200_TCs'):sid for sid,v in manifest.items()}
    found={}
    labels=None
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            name=Path(member.name).as_posix()
            if name not in wanted: continue
            sid=wanted[name]
            assert member.isfile() and member.size<20000000 and sid not in found
            header,times,ts=parse(tar.extractfile(member).read())
            assert times==manifest[sid]['times'] and len(ts)==manifest[sid]['frames'],sid
            if labels is None: labels=header
            assert header==labels,(sid,len(header))
            sd=ts.std(0)
            assert (sd<1e-8).mean()<=.05,sid
            ts=(ts-ts.mean(0))/(sd+1e-8)
            cov=LedoitWolf().fit(ts).covariance_
            d=np.sqrt(np.diag(cov))
            found[sid]=(cov/np.outer(d,d)).astype('float32')
            manifest[sid].update(cc200=name,flat=int((sd<1e-8).sum()))
    assert set(found)==set(ids),(len(found),list(set(ids)-set(found))[:5])
    np.save(root/'cc200.npy',np.stack([found[s] for s in ids]))
    (root/'paired.json').write_text(json.dumps(dict(archive_sha256=digest(archive),dataset_sha256=digest(data),
        labels=labels,subjects=manifest,warning='Athena CC200 was derived from ADHD-200. Possible atlas overlap. Exploratory only.'),indent=2))
    print('CC200 matched',len(found),'ROI count',len(labels))
if __name__=='__main__':
    with threadpool_limits(limits=1): prepare(sys.argv[1])
