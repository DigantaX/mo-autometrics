"""
Pareto front computation and recovery analysis.
Directly parallels MOLM's Pareto recovery evaluation (Section 3.5).

True Pareto = non-dominated examples in ground-truth multi-dimensional space
Predicted Pareto = non-dominated examples in predicted multi-dimensional space
Recovery rate R = |true ∩ predicted| / |true|
"""
import numpy as np
import pandas as pd


def is_dominated(point, other_points):
    """Check if a point is dominated by any other point.
    A point p dominates q if p >= q on all objectives and p > q on at least one.
    """
    for other in other_points:
        if np.all(other >= point) and np.any(other > point):
            return True
    return False


def compute_pareto_front(scores):
    """
    Find Pareto-optimal indices in a multi-objective score matrix.

    Args:
        scores: (n_examples, n_objectives) — higher is better for all

    Returns:
        pareto_idx: list of indices of non-dominated points
    """
    n = scores.shape[0]
    is_pareto = np.ones(n, dtype=bool)

    for i in range(n):
        if not is_pareto[i]:
            continue
        for j in range(n):
            if i == j or not is_pareto[j]:
                continue
            # Check if j dominates i
            if np.all(scores[j] >= scores[i]) and np.any(scores[j] > scores[i]):
                is_pareto[i] = False
                break

    return np.where(is_pareto)[0]


def pareto_recovery(true_scores, pred_scores, method_name=""):
    """
    Compute Pareto front recovery metrics.

    Args:
        true_scores: (n, d) ground-truth multi-dimensional scores
        pred_scores: (n, d) predicted multi-dimensional scores

    Returns:
        dict with recovery statistics
    """
    true_pareto_idx = set(compute_pareto_front(true_scores))
    pred_pareto_idx = set(compute_pareto_front(pred_scores))

    overlap = true_pareto_idx & pred_pareto_idx

    n_true = len(true_pareto_idx)
    n_pred = len(pred_pareto_idx)
    n_overlap = len(overlap)

    recall = n_overlap / n_true if n_true > 0 else 0
    precision = n_overlap / n_pred if n_pred > 0 else 0

    return {
        "method": method_name,
        "n_true_pareto": n_true,
        "n_pred_pareto": n_pred,
        "n_overlap": n_overlap,
        "recall": recall,
        "precision": precision,
    }


def pareto_recovery_from_latent(true_scores, latent_scores, method_name=""):
    """
    Compute Pareto recovery using latent space scores.
    Parallels MOLM's latent-PCA Pareto recovery.

    The latent scores from PLS2 encode multi-objective structure.
    We construct a predicted Pareto front in latent space and check
    how many true Pareto-optimal points it recovers.
    """
    true_pareto_idx = set(compute_pareto_front(true_scores))

    # In latent space, use all components as objectives
    latent_pareto_idx = set(compute_pareto_front(latent_scores))

    overlap = true_pareto_idx & latent_pareto_idx
    n_true = len(true_pareto_idx)
    n_overlap = len(overlap)

    return {
        "method": method_name + " (latent)",
        "n_true_pareto": n_true,
        "n_pred_pareto": len(latent_pareto_idx),
        "n_overlap": n_overlap,
        "recall": n_overlap / n_true if n_true > 0 else 0,
        "precision": n_overlap / len(latent_pareto_idx) if latent_pareto_idx else 0,
    }


def evaluate_pareto_recovery(Y_true, Y_pred_pls1, Y_pred_pls2, latent_pls2=None):
    """
    Compare Pareto recovery: PLS1 (separate) vs PLS2 (joint) vs PLS2-latent.

    This is the headline experiment — directly parallels MOLM Table 3 / Fig 4.
    """
    results = []
    results.append(pareto_recovery(Y_true, Y_pred_pls1, method_name="PLS1 (separate)"))
    results.append(pareto_recovery(Y_true, Y_pred_pls2, method_name="PLS2 (joint)"))

    if latent_pls2 is not None:
        results.append(pareto_recovery_from_latent(Y_true, latent_pls2, method_name="PLS2"))

    return pd.DataFrame(results)


if __name__ == "__main__":
    # Quick test with synthetic data
    np.random.seed(42)
    n, d = 100, 3
    true = np.random.randn(n, d)
    pred = true + np.random.randn(n, d) * 0.5

    pareto_idx = compute_pareto_front(true)
    print(f"Found {len(pareto_idx)} Pareto-optimal points out of {n}")

    recovery = pareto_recovery(true, pred, "test")
    print(f"Recovery: {recovery}")
