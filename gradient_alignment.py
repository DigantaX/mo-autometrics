"""
Gradient alignment analysis between evaluation dimensions.
Directly parallels MOLM Section 3.4 (gradient cosine similarity).

Key question: Are evaluation dimensions cooperative or conflicting?
- If cooperative → joint optimization (PLS2) should help
- If conflicting → trade-offs exist, Pareto analysis is needed
"""
import numpy as np
import pandas as pd
import itertools


def compute_gradient_alignment(weight_dict, target_names):
    """
    Compute pairwise cosine similarity between per-target weight vectors.

    This is analogous to MOLM's gradient cosine similarity between
    affinity and specificity gradients w.r.t. shared encoder parameters.

    In AutoMetrics context:
    - "Gradients" = PLS weight vectors (direction of maximum covariance)
    - "Tasks" = evaluation dimensions (helpfulness, correctness, etc.)

    Args:
        weight_dict: {target_name: weight_vector} from PLS1 or PLS2
        target_names: list of target dimension names

    Returns:
        cosine_matrix: (n_targets, n_targets) matrix of cosine similarities
    """
    n = len(target_names)
    cosine_matrix = np.eye(n)

    for i, t1 in enumerate(target_names):
        for j, t2 in enumerate(target_names):
            if i < j:
                w1 = weight_dict[t1]
                w2 = weight_dict[t2]
                norm1 = np.linalg.norm(w1)
                norm2 = np.linalg.norm(w2)
                if norm1 > 0 and norm2 > 0:
                    cos = np.dot(w1, w2) / (norm1 * norm2)
                else:
                    cos = 0.0
                cosine_matrix[i, j] = cos
                cosine_matrix[j, i] = cos

    return pd.DataFrame(cosine_matrix, index=target_names, columns=target_names)


def analyze_cooperation(cosine_matrix, target_names, threshold=0.1):
    """
    Classify dimension pairs as cooperative, conflicting, or independent.

    Parallels MOLM finding: affinity-specificity gradients are cooperative
    in 89-95% of training steps → simple scalarization outperforms adversarial.

    The same logic applies here: if most dimension pairs are cooperative,
    joint PLS2 should outperform separate PLS1.
    """
    pairs = list(itertools.combinations(range(len(target_names)), 2))
    analysis = []

    for i, j in pairs:
        cos = cosine_matrix.iloc[i, j]
        if cos > threshold:
            status = "COOPERATIVE"
        elif cos < -threshold:
            status = "CONFLICTING"
        else:
            status = "INDEPENDENT"

        analysis.append({
            "dim_1": target_names[i],
            "dim_2": target_names[j],
            "cosine": cos,
            "status": status,
        })

    df = pd.DataFrame(analysis)

    # Summary statistics (parallels MOLM's "89-95% cooperative" finding)
    n_coop = (df["status"] == "COOPERATIVE").sum()
    n_conf = (df["status"] == "CONFLICTING").sum()
    n_indp = (df["status"] == "INDEPENDENT").sum()
    n_total = len(df)

    summary = {
        "n_cooperative": n_coop,
        "n_conflicting": n_conf,
        "n_independent": n_indp,
        "pct_cooperative": 100 * n_coop / n_total,
        "mean_cosine": df["cosine"].mean(),
        "std_cosine": df["cosine"].std(),
    }

    return df, summary


def compare_alignment_pls1_vs_pls2(pls1_summary, pls2_summary, metric_names, target_names):
    """
    Compare gradient alignment under PLS1 (separate) vs PLS2 (joint).

    Key hypothesis: PLS2 should produce MORE aligned weight vectors
    because it explicitly models shared structure.
    """
    n_metrics = len(metric_names)

    # PLS1: extract mean weight vectors
    pls1_weights = {}
    for tname in target_names:
        pls1_weights[tname] = pls1_summary[tname]["mean_weights"]

    # PLS2: extract mean weight vectors
    pls2_weights = {}
    for tname in target_names:
        pls2_weights[tname] = pls2_summary[tname]["mean_weights"]

    cos_pls1 = compute_gradient_alignment(pls1_weights, target_names)
    cos_pls2 = compute_gradient_alignment(pls2_weights, target_names)

    _, summary_pls1 = analyze_cooperation(cos_pls1, target_names)
    _, summary_pls2 = analyze_cooperation(cos_pls2, target_names)

    return {
        "pls1_cosine_matrix": cos_pls1,
        "pls2_cosine_matrix": cos_pls2,
        "pls1_summary": summary_pls1,
        "pls2_summary": summary_pls2,
    }
