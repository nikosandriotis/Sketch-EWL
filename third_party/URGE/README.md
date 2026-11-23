# URGE baseline (Table 5)

`experiments/q2_competing_methods.py` compares Sketch-EWL against **URGE**
(UnceRtain Graph Embedding; Hu et al., CIKM 2017), which learns node-level
embeddings from an expected-Jaccard-similarity matrix. Because URGE produces node
embeddings, we aggregate them to whole-graph vectors by mean and sum pooling
(the URGE<sub>mean</sub> / URGE<sub>sum</sub> rows of Table 5).

URGE is a third-party C++ tool and is **not included here**. We obtained the
implementation from the URGE authors. To run the URGE rows, place its two compiled
binaries in this directory:

```
third_party/URGE/
├── ejs      # expected-Jaccard-similarity computation
└── urge     # SGD node-embedding trainer
```

The Q2 script invokes them per graph via `subprocess`, exporting each graph to a
temporary edge list. Point it at a different location with `--urge-dir <path>`.

Settings used in the paper (Sec. 4.3): the URGE defaults (dimension 128,
3 negative samples, 50M training samples). The Q2 script sets these via
`--dimensions`, `--urge-samples`, etc.

If the binaries are absent, the URGE rows are skipped and the rest of the Q2
experiment (Sketch-WL, the Sketch-EWL variants, Possible-Worlds) still runs.

## Reference

J. Hu, R. Cheng, Z. Huang, Y. Fang, and S. Luo. On Embedding Uncertain Graphs.
In *Proceedings of the 2017 ACM Conference on Information and Knowledge Management
(CIKM '17)*, pages 157-166, 2017. https://doi.org/10.1145/3132847.3132885
