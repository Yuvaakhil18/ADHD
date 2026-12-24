"""Classical baselines (scikit-learn): Logistic Regression, linear SVM, MLP on the flattened FC matrix.

All are wrapped in a Pipeline whose StandardScaler is fitted on TRAINING subjects only (no leakage),
and tuned on the same inner validation splits used by the neural models.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class OversampledMLP(ClassifierMixin, BaseEstimator):
    """MLPClassifier has no class weights, so the minority class is randomly oversampled in fit()."""

    def __init__(self, hidden=128, alpha=1e-3, max_iter=200, seed=0):
        self.hidden, self.alpha, self.max_iter, self.seed = hidden, alpha, max_iter, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        y = np.asarray(y)
        idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
        small, big = (idx0, idx1) if len(idx0) < len(idx1) else (idx1, idx0)
        extra = rng.choice(small, size=len(big) - len(small), replace=True) if len(small) else np.array([], int)
        idx = np.concatenate([np.arange(len(y)), extra]).astype(int)
        self.net_ = MLPClassifier(hidden_layer_sizes=(self.hidden,), alpha=self.alpha, max_iter=self.max_iter,
                                  random_state=self.seed)
        self.net_.fit(X[idx], y[idx])
        self.classes_ = self.net_.classes_
        return self

    def predict_proba(self, X):
        return self.net_.predict_proba(X)

    def predict(self, X):
        return self.net_.predict(X)


def make_estimator(name, seed=0):
    scaler = ("scale", StandardScaler())
    if name == "logreg":
        return Pipeline([scaler, ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]), "clf__C"
    if name == "svm":
        return Pipeline([scaler, ("clf", SVC(kernel="linear", probability=True, class_weight="balanced",
                                             random_state=seed))]), "clf__C"
    if name == "mlp":
        return Pipeline([scaler, ("clf", OversampledMLP(seed=seed))]), "clf__alpha"
    raise ValueError(name)


def fit_predict_sklearn(name, Xtr_all, y_all, train_idx, test_idx, inner_splits, grid_values, seed=0):
    """Tune on inner splits (indices refer to Xtr_all rows), refit on all outer-train subjects, predict test."""
    est, param = make_estimator(name, seed)
    cv = [(np.searchsorted(train_idx, tr), np.searchsorted(train_idx, va)) for tr, va in inner_splits]
    gs = GridSearchCV(est, {param: list(grid_values)}, cv=cv, scoring="roc_auc", refit=True, n_jobs=1)
    gs.fit(Xtr_all[train_idx], y_all[train_idx])
    prob = gs.predict_proba(Xtr_all[test_idx])[:, 1]
    return prob, {"best_param": gs.best_params_, "inner_auc": float(gs.best_score_)}
