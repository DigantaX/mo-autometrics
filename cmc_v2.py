"""
CMC v2: Fixed Conditional Metric Composition with:
1. Minimum cluster size enforcement (merges tiny clusters)
2. Paired statistical tests (PLS1 vs CMC per fold)
3. Ablation: clustering-only vs PLS-only vs CMC
"""
import numpy as np
import pandas as pd
import pickle
import matplotlib
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from scipy.stats import kendalltau, spearmanr, ttest_rel
matplotlib.rcParams['font.size'] = 11
matplotlib.rcParams['figure.dpi'] = 150


class CMC:
    """Context-Conditioned Metric Composition with min cluster size."""

    def __init__(self, n_clusters=3, n_components=1, top_n=5,
                 temperature=1.0, min_cluster_size=50):
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.top_n = top_n
        self.temperature = temperature
        self.min_cluster_size = min_cluster_size
        self.kmeans = None
        self.experts = {}
        self.X_scaler = None
        self.effective_k = None

    def _merge_small_clusters(self, labels, X_z):
        """Merge clusters smaller than min_cluster_size into nearest large cluster."""
        unique, counts = np.unique(labels, return_counts=True)
        large = [u for u, c in zip(unique, counts) if c >= self.min_cluster_size]
        small = [u for u, c in zip(unique, counts) if c < self.min_cluster_size]

        if not large:
            # All clusters too small, use single global model
            return np.zeros(len(labels), dtype=int), 1

        centers = np.array([X_z[labels == u].mean(axis=0) for u in large])
        new_labels = labels.copy()

        for s in small:
            mask = labels == s
            if mask.sum() == 0:
                continue
            centroid = X_z[mask].mean(axis=0)
            dists = np.linalg.norm(centers - centroid, axis=1)
            nearest = large[np.argmin(dists)]
            new_labels[mask] = nearest

        # Relabel to 0, 1, 2, ...
        mapping = {old: new for new, old in enumerate(sorted(set(new_labels)))}
        new_labels = np.array([mapping[l] for l in new_labels])
        return new_labels, len(mapping)

    def _compute_gates(self, X_z):
        distances = self.kmeans.transform(X_z)
        # Only use columns for clusters that survived merging
        if distances.shape[1] > self.effective_k:
            # Recompute distances to effective centers
            centers = np.array([
                X_z[self._train_labels == k].mean(axis=0)
                for k in range(self.effective_k)
            ])
            distances = np.linalg.norm(
                X_z[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2
            )
        neg_dist = -distances[:, :self.effective_k] / self.temperature
        neg_dist -= neg_dist.max(axis=1, keepdims=True)
        exp_dist = np.exp(neg_dist)
        gates = exp_dist / exp_dist.sum(axis=1, keepdims=True)
        return gates

    def fit(self, X, y):
        self.X_scaler = StandardScaler()
        X_z = self.X_scaler.fit_transform(X)

        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        raw_labels = self.kmeans.fit_predict(X_z)

        # Merge small clusters
        self._train_labels, self.effective_k = self._merge_small_clusters(raw_labels, X_z)

        # Fit expert per effective cluster
        self.experts = {}
        for k in range(self.effective_k):
            mask = self._train_labels == k
            X_k = X_z[mask]
            y_k = y[mask]

            scaler_y = StandardScaler()
            y_k_z = scaler_y.fit_transform(y_k.reshape(-1, 1)).ravel()

            pls_all = PLSRegression(n_components=self.n_components, scale=False)
            pls_all.fit(X_k, y_k_z)
            w_all = pls_all.x_weights_[:, 0]
            top_idx = np.argsort(np.abs(w_all))[::-1][:self.top_n]

            pls_sel = PLSRegression(n_components=self.n_components, scale=False)
            pls_sel.fit(X_k[:, top_idx], y_k_z)

            self.experts[k] = {
                "pls": pls_sel,
                "scaler_y": scaler_y,
                "selected_idx": top_idx,
                "n_examples": mask.sum(),
            }

        # Store training data for gate computation at test time
        self._train_X_z = X_z

    def predict(self, X):
        X_z = self.X_scaler.transform(X)

        # Compute distances to effective cluster centers
        centers = np.array([
            self._train_X_z[self._train_labels == k].mean(axis=0)
            for k in range(self.effective_k)
        ])
        distances = np.linalg.norm(
            X_z[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2
        )

        # Soft gates
        neg_dist = -distances / self.temperature
        neg_dist -= neg_dist.max(axis=1, keepdims=True)
        exp_dist = np.exp(neg_dist)
        gates = exp_dist / exp_dist.sum(axis=1, keepdims=True)

        y_pred = np.zeros(len(X))
        for k in range(self.effective_k):
            expert = self.experts[k]
            X_sel = X_z[:, expert["selected_idx"]]
            y_k_z = expert["pls"].predict(X_sel).ravel()
            y_k = expert["scaler_y"].inverse_transform(y_k_z.reshape(-1, 1)).ravel()
            y_pred += gates[:, k] * y_k

        return y_pred


def run_cv(X, Y, target_cols, method, n_splits=5, seed=42, **kwargs):
    """Run cross-validation for any method. Returns per-fold taus."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_taus = {t: [] for t in target_cols}

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        Y_train, Y_test = Y[train_idx], Y[test_idx]

        for i, t in enumerate(target_cols):
            if method == "pls1":
                scaler_X = StandardScaler()
                scaler_y = StandardScaler()
                Xz = scaler_X.fit_transform(X_train)
                yz = scaler_y.fit_transform(Y_train[:, i].reshape(-1, 1)).ravel()
                pls = PLSRegression(n_components=1, scale=False)
                pls.fit(Xz, yz)
                w = pls.x_weights_[:, 0]
                top_idx = np.argsort(np.abs(w))[::-1][:kwargs.get("top_n", 5)]
                pls2 = PLSRegression(n_components=1, scale=False)
                pls2.fit(Xz[:, top_idx], yz)
                Xz_test = scaler_X.transform(X_test)[:, top_idx]
                y_pred = scaler_y.inverse_transform(
                    pls2.predict(Xz_test).reshape(-1, 1)
                ).ravel()

            elif method == "cluster_mean":
                # Ablation: clustering only, predict cluster mean (no PLS)
                scaler_X = StandardScaler()
                Xz = scaler_X.fit_transform(X_train)
                km = KMeans(n_clusters=kwargs.get("n_clusters", 3),
                            random_state=42, n_init=10)
                km.fit(Xz)
                cluster_means = {}
                for k in range(kwargs.get("n_clusters", 3)):
                    mask = km.labels_ == k
                    if mask.sum() > 0:
                        cluster_means[k] = Y_train[mask, i].mean()
                    else:
                        cluster_means[k] = Y_train[:, i].mean()
                Xz_test = scaler_X.transform(X_test)
                test_labels = km.predict(Xz_test)
                y_pred = np.array([cluster_means[l] for l in test_labels])

            elif method == "cmc":
                cmc = CMC(
                    n_clusters=kwargs.get("n_clusters", 3),
                    top_n=kwargs.get("top_n", 5),
                    min_cluster_size=kwargs.get("min_cluster_size", 50),
                )
                cmc.fit(X_train, Y_train[:, i])
                y_pred = cmc.predict(X_test)

            tau, _ = kendalltau(Y_test[:, i], y_pred)
            fold_taus[t].append(tau)

    return fold_taus


def main():
    with open("results/results_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    X = bundle["X"]
    Y = bundle["Y"]
    target_cols = bundle["target_cols"]
    metric_names = bundle["metric_names"]

    n_splits = 5
    seed = 42
    best_k = 3  # conservative, avoids tiny clusters

    # ── Run all methods ───────────────────────────────────────
    print("="*60)
    print("CMC v2: FIXED + STATISTICAL TESTS + ABLATION")
    print("="*60)

    print("\nRunning PLS1 (AutoMetrics baseline)...")
    pls1_folds = run_cv(X, Y, target_cols, "pls1", n_splits=n_splits, seed=seed)

    print("Running Cluster-Mean (ablation: clustering only, no PLS)...")
    cm_folds = run_cv(X, Y, target_cols, "cluster_mean",
                      n_splits=n_splits, seed=seed, n_clusters=best_k)

    print("Running CMC (ours, with min_cluster_size=50)...")
    cmc_folds = run_cv(X, Y, target_cols, "cmc",
                       n_splits=n_splits, seed=seed,
                       n_clusters=best_k, min_cluster_size=50)

    # ── Results Table ─────────────────────────────────────────
    print("\n" + "="*60)
    print("RESULTS: 4-WAY COMPARISON")
    print("="*60)
    print(f"\n{'Target':15s} | {'PLS1':>10s} | {'Clust.Mean':>10s} | {'CMC':>10s} | {'Winner':>8s}")
    print("-" * 65)

    pls1_means = []
    cm_means = []
    cmc_means = []

    for t in target_cols:
        p1 = np.mean(pls1_folds[t])
        cm = np.mean(cm_folds[t])
        cc = np.mean(cmc_folds[t])
        pls1_means.append(p1)
        cm_means.append(cm)
        cmc_means.append(cc)

        scores = {"PLS1": p1, "Clust": cm, "CMC": cc}
        winner = max(scores, key=scores.get)
        print(f"  {t:13s} | {p1:>8.4f}   | {cm:>8.4f}   | {cc:>8.4f}   | {winner:>6s}")

    print("-" * 65)
    print(f"  {'MEAN':13s} | {np.mean(pls1_means):>8.4f}   | {np.mean(cm_means):>8.4f}   | {np.mean(cmc_means):>8.4f}   |")

    # ── Statistical Tests ─────────────────────────────────────
    print("\n" + "="*60)
    print("STATISTICAL TESTS (paired t-test across folds)")
    print("="*60)

    for t in target_cols:
        pls1_arr = np.array(pls1_folds[t])
        cmc_arr = np.array(cmc_folds[t])
        t_stat, p_val = ttest_rel(cmc_arr, pls1_arr)
        diff = np.mean(cmc_arr) - np.mean(pls1_arr)
        sig = "***" if p_val < 0.01 else ("**" if p_val < 0.05 else ("*" if p_val < 0.1 else "n.s."))
        print(f"  {t:15s}: CMC - PLS1 = {diff:+.4f}, t = {t_stat:+.3f}, p = {p_val:.4f} {sig}")

    # Overall
    all_pls1 = [v for t in target_cols for v in pls1_folds[t]]
    all_cmc = [v for t in target_cols for v in cmc_folds[t]]
    t_stat, p_val = ttest_rel(all_cmc, all_pls1)
    sig = "***" if p_val < 0.01 else ("**" if p_val < 0.05 else ("*" if p_val < 0.1 else "n.s."))
    print(f"\n  {'OVERALL':15s}: CMC - PLS1 = {np.mean(all_cmc)-np.mean(all_pls1):+.4f}, t = {t_stat:+.3f}, p = {p_val:.4f} {sig}")

    # ── Ablation Summary ──────────────────────────────────────
    print("\n" + "="*60)
    print("ABLATION: Does clustering alone explain the improvement?")
    print("="*60)
    print(f"\n  PLS1 (metrics only):     mean tau = {np.mean(pls1_means):.4f}")
    print(f"  Cluster-Mean (clusters only): mean tau = {np.mean(cm_means):.4f}")
    print(f"  CMC (metrics + clusters):     mean tau = {np.mean(cmc_means):.4f}")
    if np.mean(cmc_means) > np.mean(cm_means) and np.mean(cmc_means) > np.mean(pls1_means):
        print("\n  => CONFIRMED: Neither clustering alone nor PLS alone matches CMC.")
        print("     The combination of context-conditioning + metric composition is needed.")
    else:
        print("\n  => Check: one component may dominate.")

    # ── Cluster Analysis (with min size) ──────────────────────
    print("\n" + "="*60)
    print(f"CLUSTER ANALYSIS (k={best_k}, min_size=50)")
    print("="*60)
    cmc_final = CMC(n_clusters=best_k, top_n=5, min_cluster_size=50)
    cmc_final.fit(X, Y[:, 0])
    for k in range(cmc_final.effective_k):
        mask = cmc_final._train_labels == k
        expert = cmc_final.experts[k]
        selected = [metric_names[i] for i in expert["selected_idx"]]
        print(f"\n  Cluster {k} ({mask.sum()} examples):")
        print(f"    Top metrics: {selected}")
        print(f"    Mean token_count: {X[mask, metric_names.index('token_count')].mean():.0f}")
        print(f"    Mean helpfulness: {Y[mask, 0].mean():.2f}")

    # ── Figure 9v2: Clean 3-way bar chart ─────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(target_cols))
    width = 0.25

    ax.bar(x - width, pls1_means, width, label="PLS1 (AutoMetrics)",
           color="#4C72B0", alpha=0.85,
           yerr=[np.std(pls1_folds[t]) for t in target_cols], capsize=3)
    ax.bar(x, cm_means, width, label="Cluster-Mean (ablation)",
           color="#CCCCCC", alpha=0.85,
           yerr=[np.std(cm_folds[t]) for t in target_cols], capsize=3)
    ax.bar(x + width, cmc_means, width, label=f"CMC (k={best_k}, Ours)",
           color="#55A868", alpha=0.85,
           yerr=[np.std(cmc_folds[t]) for t in target_cols], capsize=3)

    ax.set_ylabel("Kendall tau (5-fold CV)", fontsize=12)
    ax.set_title("AutoMetrics vs Cluster-Mean (Ablation) vs CMC (Ours)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([t.capitalize() for t in target_cols], rotation=15)
    ax.legend(frameon=True, fancybox=True, fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig("figures/fig9_three_way_v2.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()
    print("\nSaved figures/fig9_three_way_v2.png")

    print("\nDone!")


if __name__ == "__main__":
    main()
