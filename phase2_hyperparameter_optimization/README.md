# Phase 2 — Hyperparameter Optimization

Reads the winning regressor from the Phase 1 manifest for each
dataset and optimises the full 5-encoder fusion weights and
regression hyperparameters. Stage 3 (100 reps) produces the final
reported numbers.

## Protocol

A fresh 500-point 7D Latin Hypercube Sample (different seed from
Phase 1) is generated per dataset. Successive halving:

```
Stage 1: 500 points x 10 reps   → top 20% (100 survivors)
Stage 2: 100 points x 50 reps   → top 20% (20 finalists)
Stage 3: 20 points  x 100 reps  → final reported numbers
```

Same 7D search space as Phase 1, now with all 5 encoders free
(ARNIQA fixed at weight 1.0 as the anchor). Same unified L2-normalised
feature space, same 60/20/20 protocol.

## Results

Final Phase 2 numbers (Stage 3, 100-rep median):

| Dataset | Regressor | SROCC | PLCC |
|---------|-----------|-------|------|
| KADID-10k | LWLR      | 0.9388 | — |
| CSIQ      | RBF KRR   | 0.9656 | 0.9730 |
| TID2013   | LWLR      | 0.9153 | — |
| KonIQ-10k | RBF KRR   | 0.8900 | — |
| LIVEC     | Linear KRR | 0.8449 | 0.8624 |
| SPAQ      | Linear KRR | 0.9085 | — |

Best-config encoder weights (arniqa fixed at 1.0):

| Dataset | contrique | dinov2 | clip | mae | K | gamma | lambda |
|---------|-----------|--------|------|-----|---|-------|--------|
| KADID-10k | 0.553 | 0.242 | 0.690 | 0.875 | 91 | 1.6186 | 0.2421 |
| CSIQ      | 0.558 | 0.567 | 0.556 | 0.338 | 38 | 0.1870 | 0.1132 |
| TID2013   | 0.602 | 0.169 | 0.608 | 0.575 | 58 | 17.6430 | 0.0001 |
| KonIQ-10k | 0.561 | 0.017 | 0.921 | 0.777 | 91 | 0.0279 | 0.0080 |
| LIVEC     | 0.335 | 0.131 | 0.966 | 0.212 | 97 | 18.7997 | 0.1045 |
| SPAQ      | 0.553 | 0.242 | 0.690 | 0.875 | 91 | 1.6186 | 0.2421 |

## Output

Per dataset: `phase2/lhs_design.csv`, `phase2/stage{1,2,3}.csv` (all
evaluated points per stage, with metadata), `phase2/stage{1,2,3}_reps/`
(raw per-rep SROCC/PLCC), `phase2/best_config.json` (final winning
configuration: encoder weights, K, gamma, lambda, SROCC, PLCC).

## Run

```bash
python3 phase2_clean.py --datasets kadid10k --base /path/to/RAG_IQA
python3 phase2_clean.py --datasets all --base /path/to/RAG_IQA
```

Requires Phase 1 to have completed for each dataset
(`{dataset}/phase1_manifest.json` must exist). Checkpointed at every
stage — safe to interrupt and resume.
