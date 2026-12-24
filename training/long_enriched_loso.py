"""Optional parallel worker for just the final four held-site folds. Same run function."""
from training import long_enriched as exp
if __name__=='__main__':
    folds=[fold for fold in exp.splits() if fold[0]=='loso']
    exp.splits=lambda: iter(reversed(folds))
    exp.torch.set_num_threads(1)
    with exp.threadpool_limits(limits=1): exp.run('ssl')
