"""
run_all.py — End-to-end Multi-Objective AutoMetrics pipeline.
All files in one directory. No subfolders needed.

Usage:
    pip install datasets scikit-learn pandas numpy matplotlib textblob scipy
    python run_all.py

No API keys required.
"""
import os
import numpy as np
import pandas as pd
import pickle

from prepare_helpsteer import load_helpsteer2, check_conflicts
from offline_metrics import compute_all_metrics
from pls_single import PLSSingleTarget, evaluate_pls1
from pls_multi import PLSMultiTarget, evaluate_pls2
from pareto import evaluate_pareto_recovery, compute_pareto_front
from gradient_alignment import compare_alignment_pls1_vs_pls2
from plot_results import generate_all_figures


def main(max_samples=2000, seed=42, n_splits=5, top_n_pls1=5, top_n_pls2=8):
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # ── Step 1: Load Data ─────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Loading HelpSteer2 dataset")
    print("="*60)
    df, target_cols = load_helpsteer2(max_samples=max_samples, seed=seed)
    if df is None:
        print("Failed to load data. Install: pip install datasets")
        return
    corr = check_conflicts(df, target_cols)

    # ── Step 2: Compute Offline Metrics ───────────────────────
    print("\n" + "="*60)
    print("STEP 2: Computing offline metrics (no API needed)")
    print("="*60)
    metric_df = compute_all_metrics(df, text_column="response")
    metric_names = list(metric_df.columns)
    X = metric_df.values
    Y = df[target_cols].values
    print(f"  X shape: {X.shape} ({len(metric_names)} metrics)")
    print(f"  Y shape: {Y.shape} ({len(target_cols)} targets)")

    # Handle NaN/inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Step 3: PLS1 Baseline (AutoMetrics-style) ─────────────
    print("\n" + "="*60)
    print("STEP 3: PLS1 — Single-target baseline (AutoMetrics)")
    print("="*60)
    pls1_summary, pls1_results = evaluate_pls1(
        X, Y, metric_names, target_cols, n_splits=n_splits, seed=seed, top_n=top_n_pls1
    )
    print("\nPLS1 Results (Kendall tau):")
    for tname in target_cols:
        s = pls1_summary[tname]
        print(f"  {tname:15s}: tau = {s['kendall_mean']:.4f} +/- {s['kendall_std']:.4f}")

    # ── Step 4: PLS2 Multi-Target (Our Extension) ─────────────
    print("\n" + "="*60)
    print("STEP 4: PLS2 — Multi-target joint prediction (OURS)")
    print("="*60)
    pls2_summary, pls2_results = evaluate_pls2(
        X, Y, metric_names, target_cols, n_splits=n_splits, seed=seed,
        n_components=2, top_n=top_n_pls2
    )
    print("\nPLS2 Results (Kendall tau):")
    for tname in target_cols:
        s = pls2_summary[tname]
        print(f"  {tname:15s}: tau = {s['kendall_mean']:.4f} +/- {s['kendall_std']:.4f}")

    # ── Step 5: Comparison ────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 5: PLS1 vs PLS2 Comparison")
    print("="*60)
    print(f"\n{'Target':15s} | {'PLS1 tau':>12s} | {'PLS2 tau':>12s} | {'Delta':>8s} | {'Winner':>8s}")
    print("-" * 65)
    for tname in target_cols:
        t1 = pls1_summary[tname]["kendall_mean"]
        t2 = pls2_summary[tname]["kendall_mean"]
        delta = t2 - t1
        winner = "PLS2" if delta > 0.001 else ("PLS1" if delta < -0.001 else "tied")
        print(f"  {tname:13s} | {t1:>10.4f}   | {t2:>10.4f}   | {delta:>+7.4f} | {winner:>6s}")

    # ── Step 6: Gradient Alignment Analysis ───────────────────
    print("\n" + "="*60)
    print("STEP 6: Gradient Alignment (MOLM-style)")
    print("="*60)
    alignment = compare_alignment_pls1_vs_pls2(
        pls1_summary, pls2_summary, metric_names, target_cols
    )
    print("\nPLS1 cosine similarity matrix:")
    print(alignment["pls1_cosine_matrix"].round(3))
    print(f"\nPLS1 summary: {alignment['pls1_summary']['pct_cooperative']:.0f}% cooperative")
    print(f"PLS2 summary: {alignment['pls2_summary']['pct_cooperative']:.0f}% cooperative")

    # ── Step 7: Pareto Recovery ───────────────────────────────
    print("\n" + "="*60)
    print("STEP 7: Pareto Front Recovery")
    print("="*60)

    # Fit final models on full data for Pareto analysis
    pls1_full = PLSSingleTarget(top_n=top_n_pls1)
    pls1_full.fit_all(X, Y, metric_names, target_cols)
    Y_pred_pls1 = pls1_full.predict_all(X, target_cols).values

    pls2_full = PLSMultiTarget(n_components=2, top_n=top_n_pls2)
    pls2_full.fit(X, Y, metric_names)
    Y_pred_pls2 = pls2_full.predict(X)
    latent_pls2 = pls2_full.get_latent_scores(X)

    pareto_df = evaluate_pareto_recovery(Y, Y_pred_pls1, Y_pred_pls2, latent_pls2)
    print("\nPareto Recovery Results:")
    print(pareto_df.to_string(index=False))

    true_pareto_idx = compute_pareto_front(Y)
    print(f"\n{len(true_pareto_idx)} true Pareto-optimal examples out of {len(Y)}")

    # ── Save Results ──────────────────────────────────────────
    results_bundle = {
        "pls1_summary": pls1_summary,
        "pls2_summary": pls2_summary,
        "pls1_results": pls1_results,
        "pls2_results": pls2_results,
        "alignment": alignment,
        "pareto_df": pareto_df,
        "metric_names": metric_names,
        "target_cols": target_cols,
        "X": X,
        "Y": Y,
        "Y_pred_pls1": Y_pred_pls1,
        "Y_pred_pls2": Y_pred_pls2,
        "latent_pls2": latent_pls2,
        "target_corr": corr,
    }

    with open("results/results_bundle.pkl", "wb") as f:
        pickle.dump(results_bundle, f)
    print("\nResults saved to results/results_bundle.pkl")

    # ── Generate Figures ──────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 8: Generating Figures")
    print("="*60)
    try:
        generate_all_figures(results_bundle)
    except Exception as e:
        print(f"Figure generation error: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "="*60)
    print("DONE. Check results/ and figures/ directories.")
    print("="*60)


if __name__ == "__main__":
    main()
