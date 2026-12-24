"""Run the fixed ensemble with disjoint sites in both CV levels."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from training import crossfit_ensemble as base

def main():
    split = Path('results_loso/splits.json')
    folds = json.loads(split.read_text())['outer']
    base.check_no_leakage(folds,base.ids)
    assert len(set(base.ids))==len(base.ids)==502
    base.root = Path('results_ensemble_loso')
    base.root.mkdir(exist_ok=True)
    base.torch.set_num_threads(1)
    site = base.z['site']
    base.nodes,base.adj = base.build_graphs(base.z['fc'],base.cfg['graph'])
    base.edges = base.upper_triangle(base.z['fc'])
    protocol = dict(epochs=base.epochs,model=base.cfg['model'],graph=base.cfg['graph'],
                    inner=3,outer=split.as_posix(),pretraining=False,threshold=.5,features=base.names)
    (base.root/'protocol.json').write_text(json.dumps(protocol,indent=2))
    with threadpool_limits(limits=1):
        for k,fold in enumerate(folds):
            tr,te = np.array(fold['train']),np.array(fold['test'])
            assert len(set(site[te]))==1 and set(site[tr]).isdisjoint(site[te])
            inner = [(tr[site[tr]!=s],tr[site[tr]==s]) for s in np.unique(site[tr])]
            assert len(inner)==3
            base.run(k,fold,inner)
    base.summarize(base.root/'preds',base.root/'tables')

if __name__=='__main__':
    main()
