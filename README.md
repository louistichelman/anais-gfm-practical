# Practical on Graph Foundation Models for the Annual Nepal AI School 2026

## Learning goals

The session mirrors two GFM design questions:

1. **Architecture:** build a tiny label-permutation-equivariant graph model.
2. **Training prior:** show that training on different graph priors produces different prediction rules.

The practical intentionally ignores node features so that the mechanism stays visible.

## Open in Colab

Student notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/louistichelman/anais-gfm-practical/blob/main/gfm_practical.ipynb)

Solution notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/louistichelman/anais-gfm-practical/blob/main/gfm_practical_solution.ipynb)

On Colab, run the setup cell at the top of the notebook, then continue. Use **File → Save a copy in Drive** to keep your own copy.

## Files

- `gfm_practical.ipynb` — student version with several TODOs.
- `gfm_practical_solution.ipynb` — complete runnable version.
- `gfm_utils.py` — graph generation, training, evaluation, and real-data helpers.
- `requirements.txt`

## Model

For each candidate label, the model builds a separate label channel and processes all label channels with the same message-passing network. This gives label permutation equivariance and allows a variable number of classes.

The message-passing layer keeps self and neighbor transformations separate so the same architecture can represent both positive and negative evidence from neighbors. This makes the homophily-vs-heterophily prior experiment cleaner than a vanilla smoothing-only GCN.

## Real-data protocol

The notebook loads Cora, CiteSeer, Texas, Cornell and Wisconsin through PyTorch Geometric. All original node features are ignored. For each graph, 20% of each class is revealed as context and the remaining labels are queried.

This is a diagnostic transfer experiment, not a standard benchmark comparison.

