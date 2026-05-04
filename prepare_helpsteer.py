"""
Download and preprocess HelpSteer2 dataset from HuggingFace.
HelpSteer2 has 5 human-rated dimensions per example:
  helpfulness, correctness, coherence, complexity, verbosity
"""
import pandas as pd
import numpy as np
import os

def load_helpsteer2(split="train", max_samples=2000, seed=42):
    """Load HelpSteer2 from HuggingFace datasets library."""
    try:
        from datasets import load_dataset
        ds = load_dataset("nvidia/HelpSteer2", split=split)
        df = ds.to_pandas()
    except Exception as e:
        print(f"Error loading from HuggingFace: {e}")
        print("Install with: pip install datasets")
        return None

    # Target columns (human ratings, 0-4 Likert scale)
    target_cols = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]

    # Subsample for tractability
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    # Keep relevant columns
    df = df[["prompt", "response"] + target_cols].copy()
    df["example_id"] = range(len(df))

    print(f"Loaded {len(df)} examples with {len(target_cols)} target dimensions")
    print(f"\nTarget statistics:")
    print(df[target_cols].describe().round(3))
    print(f"\nInter-dimension correlations:")
    print(df[target_cols].corr().round(3))

    return df, target_cols


def check_conflicts(df, target_cols):
    """Analyze which dimensions conflict (negative correlation = trade-off)."""
    corr = df[target_cols].corr()
    print("\n=== Dimension Conflict Analysis ===")
    for i, c1 in enumerate(target_cols):
        for j, c2 in enumerate(target_cols):
            if i < j:
                r = corr.loc[c1, c2]
                status = "COOPERATIVE" if r > 0.1 else ("CONFLICTING" if r < -0.1 else "INDEPENDENT")
                print(f"  {c1:15s} vs {c2:15s}: r = {r:+.3f}  [{status}]")
    return corr


if __name__ == "__main__":
    df, target_cols = load_helpsteer2(max_samples=2000)
    if df is not None:
        corr = check_conflicts(df, target_cols)

        # Save preprocessed data
        os.makedirs("data", exist_ok=True)
        df.to_pickle("data/helpsteer2_processed.pkl")
        print(f"\nSaved to data/helpsteer2_processed.pkl")
