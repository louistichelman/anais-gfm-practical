# Practical on Graph Foundation Models for the Annual Nepal AI School 2026

## Learning goals

The session mirrors two GFM design questions:

1. **Architecture:** build a tiny label-permutation-equivariant graph model.
2. **Training prior:** show that training on different graph priors produces different prediction rules.

The practical intentionally ignores node features so that the mechanism stays visible.

## Files

- `gfm_practical_student.ipynb` — two small implementation TODOs.
- `gfm_practical_solution.ipynb` — complete runnable version.
- `gfm_utils.py` — graph generation, training, evaluation, and real-data helpers.
- `requirements.txt`

## Suggested timing

| Time | Part |
|---|---|
| 0–8 min | Exact Bayes in a two-class SBM |
| 8–25 min | Mini-GFM implementation |
| 25–30 min | Node/label permutation tests |
| 30–45 min | Train on homophilic vs heterophilic priors |
| 45–58 min | Synthetic prior shift + real graphs |
| 58–60 min | Discussion |

## Model

For each candidate label, the model builds a separate label channel and processes all label channels with the same message-passing network. This gives label permutation equivariance and allows a variable number of classes.

The message-passing layer keeps self and neighbor transformations separate so the same architecture can represent both positive and negative evidence from neighbors. This makes the homophily-vs-heterophily prior experiment cleaner than a vanilla smoothing-only GCN.

## Real-data protocol

The notebook loads Cora, CiteSeer, Texas, Cornell and Wisconsin through PyTorch Geometric. All original node features are ignored. For each graph, 20% of each class is revealed as context and the remaining labels are queried.

This is a diagnostic transfer experiment, not a standard benchmark comparison.

## Setup

```bash
pip install -r requirements.txt
jupyter lab
```
