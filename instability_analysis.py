"""
Metric Instability Analysis: Do conflicting dimensions produce
more brittle evaluation scores under small perturbations?

Key hypothesis: Dimensions that conflict with others (helpfulness,
cosine = -0.57 with complexity) should be MORE sensitive to weight
perturbations than cooperative dimensions (verbosity, cosine = +0.90
with complexity).

This is something AutoMetrics never analyzed.
"""
import numpy as np
import pandas as pd
import pickle
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import kendalltau
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
matplotlib.rcParams['font.size'] = 11
matplotlib.rcParams['figure.dpi'] = 150


def perturb_and_measure(X, Y, target_idx, target_name, metric_names,
                        n_perturbations=200, noise_levels=None, top_n=5, seed=42):
    """
    For one target dimension:
    1. Fit PLS1 to get original weights and rankings
    2. Add random noise to weight vector
    3. Recompute rankings with perturbed weights
    4. Measure Kendall tau between original and perturbed rankings
    5. Repeat n_perturbations times per noise level

    Returns: dict with noise_levels and tau_drops per level
    """
    if noise_levels is None:
        noise_levels = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]

    rng = np.random.RandomState(seed)

    # Fit original PLS
    y = Y[:, target_idx]
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_z = scaler_X.fit_transform(X)
    y_z = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    # Stage 1: all metrics
    pls_all = PLSRegression(n_components=1, scale=False)
    pls_all.fit(X_z, y_z)
    w_all = pls_all.x_weights_[:, 0]
    top_idx = np.argsort(np.abs(w_all))[::-1][:top_n]

    # Stage 2: refit on top metrics
    X_sel = X_z[:, top_idx]
    pls = PLSRegression(n_components=1, scale=False)
    pls.fit(X_sel, y_z)
    w_original = pls.x_weights_[:, 0].copy()

    # Original predictions and ranking
    y_pred_original = pls.predict(X_sel).ravel()
    rank_original = np.argsort(np.argsort(-y_pred_original))

    results = {level: [] for level in noise_levels}

    for level in noise_levels:
        for _ in range(n_perturbations):
            # Perturb weights
            noise = rng.randn(len(w_original)) * level
            w_perturbed = w_original + noise
            # Normalize to same magnitude
            w_perturbed = w_perturbed * (np.linalg.norm(w_original) / np.linalg.norm(w_perturbed))

            # Recompute predictions with perturbed weights
            # PLS prediction: y = X @ w * beta, where beta = (t'y)/(t't) and t = Xw
            t_perturbed = X_sel @ w_perturbed
            beta = np.dot(t_perturbed, y_z) / np.dot(t_perturbed, t_perturbed)
            y_pred_perturbed = t_perturbed * beta

            rank_perturbed = np.argsort(np.argsort(-y_pred_perturbed))
            tau, _ = kendalltau(rank_original, rank_perturbed)
            results[level].append(tau)

    return {
        "target": target_name,
        "noise_levels": noise_levels,
        "tau_means": [np.mean(results[l]) for l in noise_levels],
        "tau_stds": [np.std(results[l]) for l in noise_levels],
        "top_metrics": [metric_names[i] for i in top_idx],
    }


def main():
    with open("results/results_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    X = bundle["X"]
    Y = bundle["Y"]
    target_cols = bundle["target_cols"]
    metric_names = bundle["metric_names"]
    alignment = bundle["alignment"]

    # Get cooperation score for each dimension (mean cosine with all others)
    cos_matrix = alignment["pls1_cosine_matrix"].values
    n_dims = len(target_cols)
    cooperation_scores = {}
    for i, t in enumerate(target_cols):
        others = [cos_matrix[i, j] for j in range(n_dims) if i != j]
        cooperation_scores[t] = np.mean(others)

    print("="*60)
    print("INSTABILITY ANALYSIS")
    print("="*60)
    print("\nCooperation scores (mean cosine with other dimensions):")
    for t in target_cols:
        status = "COOPERATIVE" if cooperation_scores[t] > 0.1 else "CONFLICTING"
        print(f"  {t:15s}: {cooperation_scores[t]:+.3f}  [{status}]")

    # Run perturbation analysis for each dimension
    print("\nRunning perturbation analysis (200 perturbations x 7 noise levels x 5 dims)...")
    all_results = []
    for i, t in enumerate(target_cols):
        print(f"  Processing {t}...")
        res = perturb_and_measure(X, Y, i, t, metric_names)
        all_results.append(res)

    # ── Figure 7: Instability curves ──────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))

    # Color by cooperation score: red = conflicting, blue = cooperative
    coop_values = [cooperation_scores[t] for t in target_cols]
    cmap = plt.cm.RdYlBu
    norm = plt.Normalize(vmin=min(coop_values) - 0.1, vmax=max(coop_values) + 0.1)

    for res in all_results:
        t = res["target"]
        color = cmap(norm(cooperation_scores[t]))
        tau_drop = [1.0 - m for m in res["tau_means"]]
        ax.plot(res["noise_levels"], tau_drop,
                'o-', color=color, linewidth=2.5, markersize=6,
                label=f"{t.capitalize()} (coop={cooperation_scores[t]:+.2f})")
        ax.fill_between(res["noise_levels"],
                         [d - s for d, s in zip(tau_drop, res["tau_stds"])],
                         [d + s for d, s in zip(tau_drop, res["tau_stds"])],
                         alpha=0.15, color=color)

    ax.set_xlabel("Perturbation Magnitude (noise std)", fontsize=12)
    ax.set_ylabel("Ranking Instability (1 - Kendall tau)", fontsize=12)
    ax.set_title("Metric Instability: Conflicting Dimensions Are More Brittle", fontsize=13)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig("figures/fig7_instability.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()
    print("\nSaved figures/fig7_instability.png")

    # ── Figure 8: Cooperation vs Instability scatter ──────────
    fig, ax = plt.subplots(figsize=(8, 6))

    # Use instability at noise=0.10 as the summary statistic
    noise_idx = 3  # 0.10
    for res in all_results:
        t = res["target"]
        coop = cooperation_scores[t]
        instability = 1.0 - res["tau_means"][noise_idx]
        color = cmap(norm(coop))
        ax.scatter(coop, instability, s=150, c=[color], edgecolors="black",
                   linewidths=1, zorder=5)
        ax.annotate(t.capitalize(), (coop, instability),
                    textcoords="offset points", xytext=(8, 8),
                    fontsize=11, fontweight="bold")

    # Fit trend line
    coops = [cooperation_scores[t] for t in target_cols]
    instabs = [1.0 - all_results[i]["tau_means"][noise_idx] for i in range(len(target_cols))]
    z = np.polyfit(coops, instabs, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(coops) - 0.1, max(coops) + 0.1, 50)
    ax.plot(x_line, p(x_line), '--', color='gray', alpha=0.7, linewidth=1.5)

    # Correlation
    from scipy.stats import pearsonr
    r, pval = pearsonr(coops, instabs)
    ax.set_xlabel("Cooperation Score (mean cosine with other dims)", fontsize=12)
    ax.set_ylabel("Ranking Instability at noise=0.10", fontsize=12)
    ax.set_title(f"Cooperation Predicts Stability (r = {r:.3f}, p = {pval:.3f})", fontsize=13)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig("figures/fig8_cooperation_vs_instability.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()
    print("Saved figures/fig8_cooperation_vs_instability.png")

    # ── Print summary table ───────────────────────────────────
    print("\n" + "="*60)
    print("SUMMARY: Instability at noise = 0.10")
    print("="*60)
    print(f"\n{'Dimension':15s} | {'Cooperation':>12s} | {'Instability':>12s} | {'Status':>12s}")
    print("-" * 60)
    for i, t in enumerate(target_cols):
        coop = cooperation_scores[t]
        instab = 1.0 - all_results[i]["tau_means"][noise_idx]
        status = "BRITTLE" if instab > np.median(instabs) else "STABLE"
        print(f"  {t:13s} | {coop:>+10.3f}   | {instab:>10.4f}   | {status:>10s}")

    print(f"\nCorrelation (cooperation vs instability): r = {r:.3f}, p = {pval:.3f}")
    if r < -0.5:
        print("=> CONFIRMED: Conflicting dimensions produce more brittle scores.")
    elif r > 0.5:
        print("=> UNEXPECTED: Cooperative dimensions are less stable. Investigate.")
    else:
        print("=> WEAK relationship. Consider per-pair analysis.")

    print("\nDone!")


if __name__ == "__main__":
    main()
