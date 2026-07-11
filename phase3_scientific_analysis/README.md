# Phase 3 — Scientific Analysis

CPU-only. No GPU, no evaluation. Reads Phase 2's Stage-1 landscape
(500 unbiased Latin Hypercube points per dataset) and produces
sensitivity, interaction, and robustness analyses.

## What it computes, per dataset

- **Surrogate model**: Gradient Boosting fit on the 500 Stage-1
  points, validated with 5-fold repeated cross-validation.
- **Sobol sensitivity indices** (first-order S1 and total-effect ST,
  bootstrapped 100x) for all 7 variables, computed via a
  surrogate-based Saltelli estimator.
- **Partial Dependence Plots (PDP)** with mean / std / 5th / 50th /
  95th percentile bands per variable.
- **Individual Conditional Expectation (ICE)** curves (50 subsampled
  observations) per variable.
- **Friedman H-statistics** for all 21 variable pairs, quantifying
  pairwise interaction strength.
- **Response surface** for the top interacting pair.
- **Robustness analysis**: perturbs the Phase 2 optimal encoder
  weights by ±5% / ±10% / ±20% and measures the resulting change in
  predicted SROCC.
- **Correlation matrix** across all variables and SROCC.

## Cross-dataset outputs

- **Encoder importance heatmap**: Sobol total-effect index for the 4
  free encoder weights (contrique, dinov2, clip, mae) across all 6
  datasets.
- **Synthetic vs authentic comparison**: mean encoder importance
  averaged over {KADID-10k, CSIQ, TID2013} vs {KonIQ-10k, LIVEC,
  SPAQ}.
- **Final results table**: SROCC, regressor, and surrogate R² per
  dataset.

## Results

Surrogate validation (5-fold repeated CV R²):

| Dataset | R² |
|---------|-----|
| KADID-10k | 0.886 |
| CSIQ      | 0.950 |
| TID2013   | 0.915 |
| KonIQ-10k | 0.987 |
| LIVEC     | 0.884 |
| SPAQ      | 0.879 |

Encoder importance (Sobol total-effect index):

| Encoder    | KADID-10k | CSIQ | TID2013 | KonIQ-10k | LIVEC | SPAQ |
|------------|-----------|------|---------|-----------|-------|------|
| CONTRIQUE  | 0.054 | 0.105 | 0.055 | 0.001 | 0.079 | 0.134 |
| DINOv2     | 0.008 | 0.001 | 0.005 | 0.010 | 0.061 | 0.245 |
| CLIP       | 0.001 | 0.021 | 0.005 | 0.002 | 0.335 | 0.048 |
| MAE        | 0.003 | 0.001 | 0.001 | 0.002 | 0.006 | 0.008 |

Synthetic vs authentic mean importance:

| Encoder    | Synthetic | Authentic | Diff |
|------------|-----------|-----------|------|
| CONTRIQUE  | 0.072 | 0.071 | -0.000 |
| DINOv2     | 0.005 | 0.105 | +0.101 |
| CLIP       | 0.009 | 0.129 | +0.120 |
| MAE        | 0.002 | 0.005 | +0.004 |

Top interaction pair per dataset (Friedman H²):

| Dataset | Pair | H² |
|---------|------|-----|
| KADID-10k | CONTRIQUE x log(gamma) | 0.020 |
| CSIQ      | CONTRIQUE x log(gamma) | 0.000 |
| TID2013   | CONTRIQUE x log(gamma) | 0.016 |
| KonIQ-10k | DINOv2 x log(gamma)    | 0.001 |
| LIVEC     | DINOv2 x K             | 0.000 |
| SPAQ      | K x log(lambda)        | 0.000 |

Robustness (mean |ΔSROCC| at ±20% weight perturbation):

| Dataset | Mean Δ SROCC |
|---------|--------------|
| KADID-10k | 0.0009 |
| CSIQ      | 0.0002 |
| TID2013   | 0.1142 |
| KonIQ-10k | 0.0020 |
| LIVEC     | 0.0008 |
| SPAQ      | 0.0003 |

## Output

Per dataset, under `phase3_output/{dataset}/`: `sobol_indices.csv`,
`pdp/{variable}.csv`, `ice/{variable}.csv`, `h_statistics.csv`,
`response_surfaces/{pair}.csv`, `robustness_analysis.csv`,
`correlation_matrix.csv`, `surrogate_validation.json`.

Cross-dataset, under `phase3_output/`: `fig3_encoder_importance_heatmap.csv`,
`fig7_synthetic_vs_authentic.csv`, `tab2_final_results.csv`.

## Run

```bash
python3 phase3_clean.py --results_dir /path/to/RAG_IQA/results --out_dir phase3_output
```

Requires Phase 2 to have completed for each dataset
(`{dataset}/phase2/stage1.csv` and `{dataset}/phase2/best_config.json`
must exist). Dependencies: `numpy scikit-learn`.
