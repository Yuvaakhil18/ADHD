"""Prespecified graph comparisons with nested selection and resumable outputs."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from sklearn.model_selection import LeaveOneGroupOut
from training.run_cv import run_torch
from training.splits import make_inner_splits, check_no_leakage
from training.systematic_study import output
from evaluation.metrics import summarize
from utils import load_config

CANDIDATES={'control':{},'density10':{'density':10},'density50':{'density':50},
            'low_lr':{'lr':.0001},'dropout30':{'dropout':.3}}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scheme',choices=['grouped','loso'],default='grouped');ap.add_argument('--folds',nargs='*',type=int);args=ap.parse_args()
    root=Path('results_nested_'+args.scheme);z=dict(np.load('data/fc_dataset.npz',allow_pickle=True));fc=dict(np.load('results_nested_grouped/connectivity.npz'))
    folds=json.loads((root/'splits.json').read_text())['outer'];check_no_leakage(folds,z['subject_id'])
    cfg=load_config('configs/config_real_full.yaml');cfg['paths']['results_dir']=str(root);cfg['paths']['checkpoints_dir']=str(root/'checkpoints')
    cfg['train'].update(pretrain_epochs=10,finetune_epochs=30,patience=8,min_final_epochs=1)
    protocol={'candidates':CANDIDATES,'training':cfg['train'],'selection':'mean inner ROC-AUC only','threads':2,
        'scope':'Fixed budget screening; new nested results are exploratory. Original 50-epoch pretraining outputs are preserved.'}
    (root/'graph_protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for k,f in enumerate(folds):
            if args.folds is not None and k not in args.folds:continue
            tr=np.array(f['train']);te=np.array(f['test'])
            selected_feature=json.loads((root/'preds'/'logreg_nested'/f'fold{k}.json').read_text())['selected']['feature']
            matrices=fc[selected_feature]
            if args.scheme=='grouped': inner=make_inner_splits(tr,z['y'],z['site'],z['subject_id'],3,.2,42+k,True)
            else: inner=[(tr[a],tr[b]) for a,b in LeaveOneGroupOut().split(tr,z['y'][tr],z['site'][tr])]
            (root/f'inner_fold{k}.json').write_text(json.dumps([{'train':a.tolist(),'validation':b.tolist()} for a,b in inner]))
            candidates=[]
            for name,change in CANDIDATES.items():
                cc=copy.deepcopy(cfg);cc['graph']['value']=change.get('density',30);cc['model']['dropout']=change.get('dropout',.1);cc['train']['grid']={'lr':[change.get('lr',.001)],'d':[32]}
                exp='gt_'+name;path=root/'preds'/exp/f'fold{k}.json'
                if path.exists():extra=json.loads(path.read_text())
                else:
                    print(f'{args.scheme} fold {k}: {exp}, feature={selected_feature}',flush=True)
                    p,extra=run_torch(exp,'gt_full',None,matrices,z['y'],tr,te,inner,cc,'cpu',42+k,k,root)
                    extra['feature']=selected_feature;extra['configuration']=cc
                    output(root,exp,k,z,te,p,extra)
                candidates.append((extra['best']['val_auc'],name,cc,extra))
            _,name,selected_cfg,extra=max(candidates,key=lambda x:x[0])
            import pandas as pd
            p=pd.read_csv(root/'preds'/('gt_'+name)/f'fold{k}.csv').y_prob.to_numpy()
            output(root,'gt_full',k,z,te,p,{'chosen_by_inner_auc':name,**extra})
            for base in ['gcn','gat','gt_nopre','gt_noedge','gt_nocls','gt_edgeonly']:
                if (root/'preds'/base/f'fold{k}.csv').exists():continue
                print(f'{args.scheme} fold {k}: {base}, settings from {name}',flush=True)
                p,extra=run_torch(base,base,None,matrices,z['y'],tr,te,inner,selected_cfg,'cpu',42+k,k,root)
                output(root,base,k,z,te,p,{'chosen_full_setting':name,'feature':selected_feature,**extra})
    print(summarize(root/'preds',root/'tables').to_string(index=False))

if __name__=='__main__':main()
