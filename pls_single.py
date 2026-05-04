"""
PLS1: Single-target PLS regression (AutoMetrics baseline).
Fits one PLS model per evaluation dimension independently.
"""
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy.stats import kendalltau, spearmanr


class PLSSingleTarget:
    """
    AutoMetrics-style single-target PLS.
    For each target dimension, independently:
      1. Fit PLS on all metrics → rank by |weight|
      2. Select top-n metrics
      3. Refit PLS on selected metrics
    """

    def __init__(self, n_components=1, top_n=5):
        self.n_components = n_components
        self.top_n = top_n
        self.models = {}        # target_name → fitted PLS
        self.scalers = {}       # target_name → (X_scaler, y_scaler)
        self.selected = {}      # target_name → list of selected metric names
        self.weights = {}       # target_name → weight vector over selected metrics

    def fit(self, X, y, metric_names, target_name):
        """Fit single-target PLS for one dimension."""
        X_scaler = StandardScaler()
        y_scaler = StandardScaler()
        X_z = X_scaler.fit_transform(X)
        y_z = y_scaler.fit_transform(y.reshape(-1, 1)).ravel()

        # Stage 1: fit on all metrics, rank by weight magnitude
        pls_all = PLSRegression(n_components=self.n_components, scale=False)
        pls_all.fit(X_z, y_z)
        weights_all = pls_all.x_weights_[:, 0]
        ranked_idx = np.argsort(np.abs(weights_all))[::-1][:self.top_n]

        # Stage 2: refit on selected metrics
        selected_names = [metric_names[i] for i in ranked_idx]
        X_sel = X_z[:, ranked_idx]
        pls_sel = PLSRegression(n_components=self.n_components, scale=False)
        pls_sel.fit(X_sel, y_z)

        self.models[target_name] = pls_sel
        self.scalers[target_name] = (X_scaler, y_scaler, ranked_idx)
        self.selected[target_name] = selected_names
        self.weights[target_name] = pls_sel.x_weights_[:, 0]

    def predict(self, X, target_name):
        """Predict one target dimension."""
        X_scaler, y_scaler, idx = self.scalers[target_name]
        X_z = X_scaler.transform(X)[:, idx]
        y_z_pred = self.models[target_name].predict(X_z).ravel()
        return y_scaler.inverse_transform(y_z_pred.reshape(-1, 1)).ravel()

    def get_weight_vector_full(self, target_name, n_metrics):
        """Get weight vector in original metric space (for gradient alignment)."""
        _, _, idx = self.scalers[target_name]
        w_full = np.zeros(n_metrics)
        w_full[idx] = self.weights[target_name]
        return w_full

    def fit_all(self, X, Y, metric_names, target_names):
        """Fit independently for each target dimension."""
        for i, tname in enumerate(target_names):
            self.fit(X, Y[:, i], metric_names, tname)

    def predict_all(self, X, target_names):
        """Predict all dimensions independently."""
        preds = {}
        for tname in target_names:
            preds[tname] = self.predict(X, tname)
        return pd.DataFrame(preds)


def evaluate_pls1(X, Y, metric_names, target_names, n_splits=5, seed=42, top_n=5):
    """Cross-validated evaluation of single-target PLS."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results = {t: {"kendall": [], "spearman": []} for t in target_names}
    all_weights = {t: [] for t in target_names}

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        Y_train, Y_test = Y[train_idx], Y[test_idx]

        model = PLSSingleTarget(top_n=top_n)
        model.fit_all(X_train, Y_train, metric_names, target_names)

        for i, tname in enumerate(target_names):
            y_pred = model.predict(X_test, tname)
            y_true = Y_test[:, i]

            tau, _ = kendalltau(y_true, y_pred)
            rho, _ = spearmanr(y_true, y_pred)
            results[tname]["kendall"].append(tau)
            results[tname]["spearman"].append(rho)

            w = model.get_weight_vector_full(tname, X.shape[1])
            all_weights[tname].append(w)

    # Summary
    summary = {}
    for tname in target_names:
        summary[tname] = {
            "kendall_mean": np.mean(results[tname]["kendall"]),
            "kendall_std": np.std(results[tname]["kendall"]),
            "spearman_mean": np.mean(results[tname]["spearman"]),
            "spearman_std": np.std(results[tname]["spearman"]),
            "mean_weights": np.mean(all_weights[tname], axis=0),
        }

    return summary, results
