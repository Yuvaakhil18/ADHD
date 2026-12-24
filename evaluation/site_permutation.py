"""Development-only site-conditional permutation diagnostic, seed 2026."""
from evaluation.locked_reproduction import folds, site, y, spectral, upper_triangle, np, pd, dest
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

with threadpool_limits(limits=1):
    cov = np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)
    logs = spectral(cov, np.log)
    rng = np.random.default_rng(2026)
    labels = np.tile(y, (100, 1))
    groups = [np.flatnonzero(site == s) for s in np.unique(site)]
    for target in labels[1:]:
        for group in groups:
            target[group] = rng.permutation(target[group])
    predictions = np.zeros(labels.shape)
    for k, fold in enumerate(folds):
        tr, te = fold['train'], fold['test']
        reference = spectral(-.5 * logs[tr].mean(0), np.exp)
        features = upper_triangle(spectral(reference @ cov @ reference, np.log))
        scaled = StandardScaler().fit(features[tr]).transform(features)
        train, test = scaled[tr], scaled[te]
        for i, target in enumerate(labels):
            model = LogisticRegression(C=.0001, solver='liblinear', class_weight='balanced', random_state=45+10*k)
            predictions[i,te] = model.fit(train,target[tr]).predict_proba(test)[:,1]
    rows = []
    for target, prob in zip(labels,predictions):
        rows.append(dict(site_macro_auc=np.mean([roc_auc_score(target[g],prob[g]) for g in groups]),
                         pooled_auc=roc_auc_score(target,prob),accuracy=np.mean((prob>=.5)==target)))
    scores = pd.DataFrame(rows)
    scores.to_csv(dest/'site_permutation_seed2026.csv',index_label='permutation')
    null = scores.iloc[1:]
    print(pd.DataFrame(dict(observed=scores.iloc[0],null_mean=null.mean(),p=(1+(null>=scores.iloc[0]).sum())/100)))
