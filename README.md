# Multi-Objective AutoMetrics: Context-Conditioned Metric Composition for Multi-Dimensional LLM Evaluation

Extending [AutoMetrics](https://github.com/SALT-NLP/autometrics) (Ryan et al., ICLR 2026) with multi-objective analysis and context-conditioned metric composition.

## Motivation

AutoMetrics composes evaluation metrics via PLS regression to approximate a single human judgment signal. But real evaluation is multi-dimensional: helpfulness, correctness, coherence, complexity, and verbosity can conflict with each other. AutoMetrics treats each dimension independently and never examines the interaction structure between them.

We ask: **do evaluation dimensions cooperate or conflict, and does it matter for metric composition?**

## Key Findings

### 1. Evaluation dimensions form conflicting gradient subspaces

PLS weight vectors for different dimensions point in opposing directions. Helpfulness and complexity have cosine similarity of **-0.57**, meaning the metrics that predict helpful responses are the *opposite* of those that predict complex ones. Only **50%** of dimension pairs are cooperative.

### 2. Each dimension depends on a distinct metric subspace

`bullet_ratio` and `has_structured_output` drive helpfulness. `token_count` and `char_count` drive complexity/verbosity. `vocabulary_richness` and `sentiment_polarity` drive coherence. These metric subspaces are largely non-overlapping.

### 3. Dimensions with concentrated metric support are more brittle

Under weight perturbation, coherence (backed by only 2 unique metrics) shows **4x higher ranking instability** (0.105) than verbosity (backed by 4-5 correlated metrics, instability = 0.022).

### 4. Context-conditioned composition selectively improves conflict-heavy dimensions

We propose **Context-Conditioned Metric Composition (CMC)**, which clusters responses by type and fits specialized PLS experts per cluster. CMC improves mean Kendall tau by **+4.7%** over AutoMetrics, with the largest gains on conflict-heavy dimensions (helpfulness +30%, correctness +37%, complexity +4.8% with p=0.023). Ablation confirms both clustering and regression are needed.

## Results

### CMC vs AutoMetrics (5-fold CV, HelpSteer2, n=2000)

| Dimension | PLS1 (AutoMetrics) | CMC (Ours) | Change | Relative |
|---|---|---|---|---|
| Helpfulness | 0.060 | 0.078 | +0.018 | +30% |
| Correctness | 0.066 | 0.090 | +0.024 | +37% |
| Coherence | 0.080 | 0.073 | -0.007 | -9% |
| Complexity | 0.341 | 0.358 | +0.017 | +4.8% (p=0.023) |
| Verbosity | 0.450 | 0.446 | -0.005 | -1% |
| **Mean** | **0.199** | **0.209** | **+0.009** | **+4.7%** |

CMC selectively improves dimensions affected by cross-objective conflict, matching theoretical predictions from gradient alignment analysis.

### Ablation

| Method | Mean tau | Notes |
|---|---|---|
| Cluster-Mean (clustering only) | 0.136 | Clustering alone is insufficient |
| PLS1 (regression only) | 0.199 | AutoMetrics baseline |
| CMC (clustering + regression) | 0.209 | Combination needed |

## Figures

| Figure | Description |
|---|---|
| `fig2_gradient_alignment.png` | Evaluation dimensions form conflicting gradient subspaces |
| `fig6_metric_importance.png` | Each dimension depends on a distinct metric subspace |
| `fig7_instability.png` | Dimensions with concentrated metric support show higher perturbation sensitivity |
| `fig9_three_way_v2.png` | CMC improves over global composition; ablation confirms both components needed |
| `fig10_cmc_improvement.png` | CMC provides gains on conflict-heavy dimensions, small losses on cooperative ones |

## Connection to Multi-Objective Learning

This project applies the same analytical framework from multi-objective antibody optimization ([MOLM](https://github.com/DigantaX/molm-pipeline), Das et al., in preparation for *Bioinformatics* OUP) to LLM evaluation:

| Concept | MOLM (Antibody Engineering) | This Project (LLM Evaluation) |
|---|---|---|
| Competing objectives | Affinity vs Specificity | Helpfulness vs Complexity |
| Gradient alignment | 89-95% cooperative | 50% cooperative |
| Joint training effect | Helps (tasks share structure) | Hurts conflicting dims |
| Context conditioning | Not needed (cooperative) | CMC improves conflict-heavy dims |

The key cross-domain insight: **gradient cooperation rate predicts when joint composition helps vs hurts**, and context-conditioning resolves failures that global composition cannot.

## Quick Start

```bash
conda create -n mo-autometrics python=3.10 -y
conda activate mo-autometrics
pip install numpy pandas scikit-learn matplotlib textblob scipy datasets
python -m textblob.download_corpora
python run_all.py           # PLS1 vs PLS2 + gradient analysis
python instability_analysis.py   # perturbation robustness
python cmc_v2.py            # context-conditioned composition
```

No API keys required. Runs entirely on local compute with offline text metrics.

## File Descriptions

| File | Purpose |
|---|---|
| `run_all.py` | Main pipeline: data, metrics, PLS1 vs PLS2, gradient analysis |
| `prepare_helpsteer.py` | Downloads and preprocesses HelpSteer2 dataset |
| `offline_metrics.py` | 22 offline text metrics (no API needed) |
| `pls_single.py` | PLS1 single-target regression (AutoMetrics baseline) |
| `pls_multi.py` | PLS2 multi-target regression (joint extension) |
| `pareto.py` | Pareto front computation utilities |
| `gradient_alignment.py` | Cosine similarity between dimension weight vectors |
| `plot_results.py` | Figure generation for PLS1 vs PLS2 analysis |
| `instability_analysis.py` | Perturbation robustness analysis |
| `cmc_v2.py` | Context-Conditioned Metric Composition with ablation and statistical tests |

## Limitations

- Only offline text metrics (no LLM judges); weaker signal than full AutoMetrics with API-generated judges
- Single dataset (HelpSteer2); broader validation needed
- Overall CMC improvement (p=0.107) is suggestive but not significant at conventional thresholds
- Only complexity reaches statistical significance (p=0.023) individually

## References

- Ryan, M.J., Zhang, Y., Salunkhe, A., Chu, Y., Xu, D., & Yang, D. (2026). AutoMetrics: Approximate Human Judgments with Automatically Generated Evaluators. ICLR 2026.
- Das, D., Cui, F., & Yang, H. Multi-Objective Learning for Antibody Sequence Co-Optimization: Generalization Under Sparse Binary Supervision. In preparation for Bioinformatics (OUP).

## Author

Diganta Das — B.S. Applied Mathematics, Rochester Institute of Technology

## License

MIT
