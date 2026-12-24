"""Verify FreeSurfer identities, anatomy flags and regional measurement compatibility."""
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing.fetch_structural import files,cache
from training.paired_atlas import z,ids

out=Path('results_structural53')
def read_stats(folder):
    parsed={}
    for name in files:
        lines=(folder/name).read_text(encoding='latin1').splitlines()
        if '# subjectname '+folder.name not in [s.strip() for s in lines]:
            raise ValueError('subject mismatch')
        head=next(s for s in lines if s.startswith('# ColHeaders')).split()[2:]
        rows=[dict(zip(head,s.split(),strict=True)) for s in lines if s.strip() and not s.startswith('#')]
        if name=='aseg.stats':
            icv=float(next(s for s in lines if s.startswith('# Measure EstimatedTotalIntraCranialVol')).split(',')[3])
            for row in rows:
                if int(row['SegId']) in (10,11,12,13,17,18,26,49,50,51,52,53,54,58):
                    parsed['aseg_'+row['SegId']]=float(row['Volume_mm3'])/icv
        else:
            hemi=name[:2]
            assert '# hemi '+hemi in [s.strip() for s in lines]
            for row in rows:
                key=hemi+'_'+row['StructName']
                parsed[key+'_thickness']=float(row['ThickAvg'])
                parsed[key+'_volume']=float(row['GrayVol'])/icv
    vals=np.array(list(parsed.values()))
    if len(parsed)!=150 or not np.isfinite(vals).all() or vals.min()<=0:
        raise ValueError('measurements')
    return parsed

def main():
    out.mkdir(exist_ok=True)
    d=pd.concat([pd.read_csv(p,encoding='latin1') for p in Path('data/raw/aal').glob('*/*phenotypic.csv')])
    d=d[d['ScanDir ID'].isin(ids.astype(int))].set_index('ScanDir ID').loc[ids.astype(int)]
    assert d.index.is_unique and np.array_equal(d.Site,z['site'])
    rows=[]; features=[];columns=None
    for sid,loc,qc,label in zip(ids,z['site'],d.QC_Anatomical_1,z['y']):
        folder=cache/sid.zfill(7)
        present=all((folder/name).exists() for name in files)
        values={}
        reason='missing_files'
        if present:
            try:
                values=read_stats(folder)
                if columns is None: columns=sorted(values)
                assert sorted(values)==columns
                reason='included' if qc==1 else 'qc_not_1'
            except (ValueError,StopIteration,ZeroDivisionError) as e:
                reason='invalid_'+str(e)
        rows.append(dict(subject_id=sid,site=loc,label=label,anatomical_1=qc,complete=present,reason=reason))
        features.append(values if reason=='included' else {})
    table=pd.DataFrame(rows)
    table.to_csv(out/'audit.csv',index=False)
    print(pd.crosstab(table.site,table.reason));print(pd.crosstab(table.reason,table.label))
    print('complete',table.complete.sum(),'of',len(table))
    np.savez(out/'structural.npz',ids=ids,x=pd.DataFrame(features,columns=columns).to_numpy(),columns=np.array(columns))
if __name__=='__main__': main()
