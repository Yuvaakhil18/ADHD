"""Read only completed WiDS out-of-fold scores. Export aggregate diagnostics."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from scipy.stats import binomtest
from training.wids_cv import ROOT, REPORT, load

def run():
    predictions = pd.read_csv(ROOT/'predictions.csv',dtype={'participant_id':str})
    data,folds = load()
    metrics = pd.read_csv(REPORT/'summary.csv',index_col=0)
    ref = predictions.query("model=='majority'").set_index('participant_id')
    for k,fold in enumerate(folds):
        assert set(ref.index[ref.fold==k]) == set(data['ids'][fold['test']])
    assert np.array_equal(ref.loc[data['ids'],'label'],data['y'])
    y = ref.label.to_numpy()
    scores = predictions.pivot(index='participant_id',columns='model',values='p_adhd').loc[ref.index]
    assert scores.shape==(1213,21) and np.isfinite(scores).all().all()
    assert (predictions.predicted_class==(predictions.p_adhd>=.5)).all()
    comparisons=[]
    for name in scores:
        correct=(scores[name]>=.5)==y
        assert correct.sum()==metrics.loc[name,'correct']
        mode=name.split('_')[-1]
        if mode in ('background','questionnaire') and not name.startswith('metadata'):
            base=(scores['metadata_'+mode]>=.5)==y
            gain=int((correct & ~base).sum())
            loss=int((~correct & base).sum())
            comparisons.append(dict(model=name,gains=gain,losses=loss,net=gain-loss,
                                    paired_p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.))
    pd.DataFrame(comparisons).to_csv(REPORT/'paired.csv',index=False)
    names=['logreg','svm','mlp','gcn','gat','gt_full']
    labels=['Logistic regression','Linear SVM','MLP','GCN','GAT','Graph Transformer']
    modes=['imaging','background','questionnaire']
    titles=['Connectivity','Connectivity + background','Connectivity + background + SDQ']
    colors=['#2864A3','#087C73','#B75118']
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,metric,title in zip(axes,['accuracy','balanced_accuracy'],['Accuracy','Balanced accuracy']):
        for j,mode in enumerate(modes):
            vals=[100*metrics.loc[name+'_'+mode,metric] for name in names]
            ax.barh(np.arange(6)+.23*(j-1),vals,.22,color=colors[j],label=titles[j])
        ax.axvline(100*metrics.loc['majority',metric],ls='--',color='#303842',lw=1.4,label='Majority baseline')
        ax.axvline(80,ls=':',color='#858585',lw=1)
        ax.set(yticks=np.arange(6),yticklabels=labels,xlabel='Percent',xlim=(0,100),title=title)
        ax.invert_yaxis()
        ax.spines[['right','top']].set_visible(False)
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.1),ncol=2,frameon=False)
    fig.savefig(REPORT/'comparison.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for name,label,color in zip(['gt_full_'+m for m in modes]+['metadata_questionnaire'],titles+['Background + SDQ'],colors+['#584895']):
        fpr,tpr,_=roc_curve(y,scores[name])
        precision,recall,_=precision_recall_curve(y,scores[name])
        axes[0].plot(fpr,tpr,label=label,color=color)
        axes[1].plot(recall,precision,color=color)
    axes[0].plot([0,1],[0,1],ls='--',color='gray')
    axes[1].axhline(y.mean(),ls='--',color='gray')
    axes[0].set(title='Graph Transformer and metadata control',xlabel='False positive rate',ylabel='True positive rate')
    axes[1].set(title='Precision and recall',xlabel='Recall',ylabel='Precision',ylim=(0,1.02))
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(REPORT/'transformer_curves.png',dpi=160)
    plt.close(fig)
    print('All 21 configurations verified against the original fold IDs and labels.')

if __name__ == '__main__':
    run()
