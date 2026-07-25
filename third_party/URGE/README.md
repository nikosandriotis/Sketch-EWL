# URGE baseline (Q2)

`q2_competing_methods.py` compares Sketch-EWL against **URGE** (Hu et al.,
*Unsupervised Representation learning of Graph Embedding*), which learns
node-level embeddings by factorising an expected-Jaccard-similarity matrix.
Because URGE produces node embeddings, we aggregate them to whole-graph vectors
by mean and sum pooling (the `URGE_mean` / `URGE_sum` rows of Table 5).

URGE is a third-party C++ tool and is **not vendored here**. To run the URGE
rows, obtain the reference implementation and place its two compiled binaries in
this directory so the layout is:

```
third_party/URGE/
├── ejs      # expected-Jaccard-similarity computation
└── urge     # SGD node-embedding trainer
```

The Q2 script invokes them per graph via `subprocess`, exporting each graph to a
temporary edge-list. Point it at a different location with `--urge-dir <path>`.

Reference implementation: the original URGE repository (see the URGE citation in
the paper, `\cite{urge}`). Build `ejs` and `urge` per that repository's
instructions, then copy the two executables here.

Defaults used in the paper (Sec. 4.2.2): dimension 128, 3 negative samples,
50M training samples — the URGE defaults. The Q2 script sets these via
`--dimensions`, `--urge-samples`, etc.

If the binaries are absent, the URGE rows are skipped and the rest of Q2
(Sketch-WL, Sketch-EWL variants, Possible-Worlds) still runs.
