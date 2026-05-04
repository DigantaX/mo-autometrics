"""
PLS2: Multi-target PLS regression (our extension).
Jointly predicts ALL evaluation dimensions in a shared latent space.

Key insight: Just as MOLM's shared encoder captures trade-off geometry
between affinity and specificity, PLS2's shared latent components
capture trade-off geometry between evaluation dimensions.
"""
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy.stats import kendalltau, spearmanr


class PLSMultiTarget:
    """
    Multi-target PLS2: jointly predict all evaluation dimensions.

    Differences from PLS1 (AutoMetrics baseline):
      - Single shared latent space across all targets
      - Weight vector captures JOINT importance of metrics
      - Latent scores encode multi-objective structure
    """

    def __init__(self, n_components=2, top_n=8):
        self.n_components = n_components
        self.top_n = top_n
        self.model = None
        self.X_scaler = None
        self.Y_scaler = None
        self.selected_idx = None
        self.selected_names = None
        self.weights = None  # (n_metrics, n_components)

    def fit(self, X, Y, metric_names):
        """Fit multi-target PLS2."""
        self.X_scaler = StandardScaler()
        self.Y_scaler = StandardScaler()
        X_z = self.X_scaler.fit_transform(X)
        Y_z = self.Y_scaler.fit_transform(Y)

        # Stage 1: fit on all metrics
        pls_all = PLSRegression(n_components=self.n_components, scale=False)
        pls_all.fit(X_z, Y_z)

        # Rank metrics by L2 norm of weight across components
        # (captures importance across the entire multi-target space)
        weight_norms = np.linalg.norm(pls_all.x_weights_, axis=1)
        ranked_idx = np.argsort(weight_norms)[::-1][:self.top_n]

        # Stage 2: refit on selected metrics
        self.selected_idx = ranked_idx
        self.selected_names = [metric_names[i] for i in ranked_idx]
        X_sel = X_z[:, ranked_idx]

        self.model = PLSRegression(n_components=min(self.n_components, len(ranked_idx)), scale=False)
        self.model.fit(X_sel, Y_z)
        self.weights = self.model.x_weights_  # (top_n, n_components)

    def predict(self, X):
        """Predict all target dimensions jointly."""
        X_z = self.X_scaler.transform(X)[:, self.selected_idx]
        Y_z_pred = self.model.predict(X_z)
        return self.Y_scaler.inverse_transform(Y_z_pred)

    def get_latent_scores(self, X):
        """Get latent scores — analogous to MOLM latent representations."""
        X_z = self.X_scaler.transform(X)[:, self.selected_idx]
        return self.model.transform(X_z)

    def get_per_target_weights(self, n_metrics, target_names):
        """
        Extract per-target weight contribution from PLS2.
        Uses the Y-loadings to decompose shared weights into per-target effects.
        Returns dict: target_name → weight vector in original metric space.

        This enables gradient alignment analysis (MOLM-style).
        """
        # Y-loadings: how each target relates to latent components
        Q = self.model.y_loadings_   # (n_targets, n_components)
        W = self.model.x_weights_    # (top_n, n_components)

        per_target = {}
        for i, tname in enumerate(target_names):
            # Effective weight for this target = W @ Q[i] (weighted by target loading)
            w_target = W @ Q[i]
            # Map back to full metric space
            w_full = np.zeros(n_metrics)
            w_full[self.selected_idx] = w_target
            per_target[tname] = w_full
        return per_target


def evaluate_pls2(X, Y, metric_names, target_names, n_splits=5, seed=42,
                  n_components=2, top_n=8):
    """Cross-validated evaluation of multi-target PLS2."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results = {t: {"kendall": [], "spearman": []} for t in target_names}
    all_per_target_weights = {t: [] for t in target_names}

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        Y_train, Y_test = Y[train_idx], Y[test_idx]

        model = PLSMultiTarget(n_components=n_components, top_n=top_n)
        model.fit(X_train, Y_train, metric_names)
        Y_pred = model.predict(X_test)

        for i, tname in enumerate(target_names):
            tau, _ = kendalltau(Y_test[:, i], Y_pred[:, i])
            rho, _ = spearmanr(Y_test[:, i], Y_pred[:, i])
            results[tname]["kendall"].append(tau)
            results[tname]["spearman"].append(rho)

        ptw = model.get_per_target_weights(X.shape[1], target_names)
        for tname in target_names:
            all_per_target_weights[tname].append(ptw[tname])

    # Summary
    summary = {}
    for tname in target_names:
        summary[tname] = {
            "kendall_mean": np.mean(results[tname]["kendall"]),
            "kendall_std": np.std(results[tname]["kendall"]),
            "spearman_mean": np.mean(results[tname]["spearman"]),
            "spearman_std": np.std(results[tname]["spearman"]),
            "mean_weights": np.mean(all_per_target_weights[tname], axis=0),
        }

    return summary, results
