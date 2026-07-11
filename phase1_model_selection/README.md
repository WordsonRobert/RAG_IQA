# Phase 1 — Model Selection

Determines which of 6 regression methods is best for each dataset,
under an identical optimisation budget, using the 2-encoder
ARNIQA+CONTRIQUE feature space.

## Candidate regressors

`linear_krr`, `rbf_krr`, `nw` (Nadaraya-Watson), `lwlr` (locally
weighted linear regression), `rks_krr` (random-kitchen-sinks
approximation of RBF), `gpr` (Gaussian process regression).

## Protocol

One shared 7-dimensional Latin Hypercube Sample (500 points) is
generated and evaluated by all 6 regressors — identical
configurations, so any performance difference is attributable only
to the regression method. Successive halving:

```
500 points x 5 reps  → top 20% (100 survivors)
100 points x 20 reps → final regressor ranking
```

Search space (7D, canonical, shared by all regressors — unused
dimensions are ignored per regressor rather than sampled separately):

```
w_arniqa    = 1.0  (fixed anchor)
w_contrique ∈ [0, 1]
w_dinov2    ∈ [0, 1]
w_clip      ∈ [0, 1]
w_mae       ∈ [0, 1]
K           ∈ [5, 100]
log10(gamma) ∈ [-2, 2]   (ignored by linear_krr)
log10(lambda) ∈ [-4, 1]  (ignored by nw)
```

Winner selected by Pareto-aware lexicographic ranking: (1) highest
20-rep median SROCC among survivors, (2) lower runtime as tiebreak,
(3) lower GPU memory, (4) simpler model.

Feature space: each encoder is L2-normalised independently, weighted,
concatenated, then the full fused vector is L2-normalised again —
retrieval (cosine similarity) and regression operate in the same
unit-hypersphere geometry.

Protocol: 60/20/20 reference-disjoint split (KADID-10k, CSIQ,
TID2013) or index-based split (KonIQ-10k, LIVEC, SPAQ).

## Results

| Dataset | Winning regressor | Best SROCC (20-rep median) |
|---------|-------------------|------------------------------|
| KADID-10k | LWLR             | 0.9415 |
| CSIQ      | RBF KRR          | 0.9646 |
| TID2013   | LWLR             | 0.9151 |
| KonIQ-10k | RBF KRR          | 0.8829 |
| LIVEC     | Linear KRR       | 0.8397 |
| SPAQ      | Linear KRR       | 0.9072 |

## Output

Per dataset, per regressor: `{regressor}/phase1/lhs_results.csv`
(Stage 1, all 500 points), `{regressor}/phase1/survivors.csv`
(Stage 2, 100 survivors), `{regressor}/phase1/rep_results/` (raw
per-rep SROCC/PLCC). Per dataset: `phase1_manifest.json` recording
the winning regressor and full ranking.

## Run

```bash
python3 phase1_clean.py --datasets kadid10k --base /path/to/RAG_IQA
python3 phase1_clean.py --datasets kadid10k csiq tid2013 koniq10k livec spaq --base /path/to/RAG_IQA
```

Requires `features/{dataset}/{arniqa,contrique,dinov2,clip,mae}_{train,test}.h5`
from the extraction step. Checkpointed after every point — safe to
interrupt and resume.
