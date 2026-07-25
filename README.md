# Sketch-EWL: Sampling-Free Uncertain Graph Embeddings

Reference implementation and experiment reproduction for the KDD submission
*"Sketch-EWL: Embedding Whole Uncertain Graphs"* (a.k.a. *E-WL: Sampling-Free
Uncertain Graph Embeddings*).

Sketch-EWL embeds an entire uncertain (probabilistic) graph into a fixed-length
vector with **no possible-world enumeration, no training, and no sampling**. Its
two stages are both deterministic:

1. **Expected-WL (E-WL)** — a probabilistic Weisfeiler–Lehman refinement that
   colours each node by the closed-form **mean and variance** of its
   neighbourhood label counts (the exact first two Possible-World moments,
   computed in `O(T·|E|)` time), then bins and hashes them into a token.
2. **Count-sketch encoder** — a fixed, data-independent signed count-sketch that
   compresses the E-WL token multiset into a `d`-dimensional vector, independently
   per graph. Because the sketch is linear, E-WL's guarantees carry end-to-end to
   the final embedding.

## Repository structure

```
Sketch-EWL/
├── sketch_ewl/                     core package (our method)
│   ├── wl.py                         E-WL (ExpectedWLHashing, Alg. 1) + standard WL
│   ├── encoder.py                    count-sketch encoder = Sketch-EWL / Sketch-EWL_mu
│   ├── sketch_wl.py                  Sketch-WL (det. WL + our count-sketch pooler)
│   ├── graph.py                      CSRGraph container + converters
│   ├── io.py                         probabilistic edge-list loader
│   └── parallel.py                   order-preserving across-graph parallel encoding
│
├── baselines/                      baseline methods (Tables 3-5)
│   ├── graph2vec.py                  Graph2Vec (deterministic-WL + Doc2Vec)
│   ├── gine.py / gine_moment.py      GINE, GINE-moment
│   ├── infograph.py / infograph_moment.py   InfoGraph (IG), IG-moment
│   ├── pna.py                        GINE-PNA (multi-aggregator)
│   ├── pyg_convert.py                CSR -> PyG conversion helpers
│   └── nx_expected_wl.py             NetworkX+dense E-WL (App. E dense baseline)
│
├── third_party/
│   ├── URGE/README.md                how to build the URGE binaries (Q2)
│   └── pna/                          vendored PNA reference layers
│
├── data/
│   ├── csr_io.py                     CSR cache + batch loading
│   ├── build_csr_cache.py            offline CSR memmap-cache builder
│   ├── synthetic/
│   │   ├── generate_clustering_datasets.py   Unc_Patterns + Struct_Prob generators
│   │   └── make_labels_csv.py         labels.txt -> labels.csv (loader index)
│   ├── brain/
│   │   ├── data/                      D1-D4 (.h5 / .1D), shipped
│   │   └── edgelists/                 per-subject edge lists
│   └── netrepo/
│       ├── probability_assignment.py  p = 1 - e^{-w/2} for Network Repository graphs
│       └── README.md                  how to obtain + prepare the 137 graphs
│
└── experiments/
    ├── common.py                     shared paths, loaders, clustering + fold eval
    ├── q1_clustering.py              Table 3  (unsupervised clustering)
    ├── q1_brain_classification.py    Table 4  (brain classification, inductive)
    ├── q2_competing_methods.py       Table 5  (vs Possible-Worlds + URGE)
    ├── q3_scalability.py             Fig. 4 + App. D  (137 NR graphs, E-WL vs WL)
    ├── sensitivity.py                App. B  (N_bin x d sweep)
    ├── plot_sensitivity.py           App. B  (Fig. 5)
    ├── system_optimizations.py       App. E  (CSR+COO aggregation, parallel hashing)
    └── plot_system_optimizations.py  App. E  (Figs. 6-8)
```

## Methods and naming

| Paper name        | What it is                                   | Where |
|-------------------|----------------------------------------------|-------|
| Graph2Vec         | deterministic WL -> Doc2Vec (prob-blind)     | baselines/graph2vec.py |
| Sketch-WL         | deterministic WL -> count-sketch (prob-blind)| sketch_ewl.sketch_wl |
| Sketch-EWL_mu     | Expected-WL (mean) -> count-sketch (ablation)| sketch_ewl.encoder (`use_variance=False`) |
| Sketch-EWL        | Expected-WL (mean+variance) -> count-sketch  | sketch_ewl.encoder (`use_variance=True`) |
| GINE / GINE-moment| GINEConv (edge `[p]` / `[p,p(1-p)]`+node moments) | baselines/gine* |
| InfoGraph / IG-moment | local-global MI (same feature variants)  | baselines/infograph* |
| GINE-PNA          | multi-aggregator PNA, edges `[p, p(1-p)]`    | baselines/pna |
| Possible-Worlds (PW_k) | sample k worlds, Graph2Vec each, average | q2_competing_methods |
| MC-WL (MC-WL_k)   | sample k worlds, count-sketch standard-WL tokens, average — unbiased MC estimate of the PWS WL kernel (no Doc2Vec vocab blow-up) | q2_competing_methods |
| URGE + pooling    | node embeddings, mean/sum pooled             | third_party/URGE |

Default hyperparameters follow the paper: synthetic `T=3, d=128, N_bin=16`;
brain `T=1, N_bin=32, d=256` with a random forest (300 trees) downstream; GNN
baselines `hidden=32` (clustering) / `64` (brain), 4 layers, 100 epochs.

## Install

Python 3.9 (the paper's environment). `requirements.txt` installs everything
needed to run **all** experiments, including the GNN baselines (CPU wheels
reproduce every result):

```
pip install -r requirements.txt
```

Two externals are set up separately and are only needed for one baseline / one
experiment each (everything else runs without them): the **URGE** binary for one
Q2 baseline (`third_party/URGE/README.md`) and the **Network Repository** graphs
for Q3 (`data/netrepo/README.md`).

## Reproducing each result

### Data preparation (synthetic)

```
cd data/synthetic
# Unc_Patterns (Table 3), 10K nodes
python generate_clustering_datasets.py --dataset-type unc_patterns_hard \
    --output-dir ../synthetic/unc_patterns_hard_10k --n-nodes 10000 \
    --class-sep 0.6 --graphs-per-class 50
# Struct_Prob (Table 3), 100K nodes
python generate_clustering_datasets.py --dataset-type struct_prob_hard \
    --output-dir ../synthetic/struct_prob_hard_100k --n-nodes 100000 \
    --class-sep 0.6 --graphs-per-class 30
# Q2 dataset (Table 5), 1K nodes (BA, m=2)
python generate_clustering_datasets.py --dataset-type unc_patterns_hard \
    --output-dir ../synthetic/unc_patterns_hard_1k --n-nodes 1000 \
    --class-sep 0.6 --graphs-per-class 50
# then build the loader index + CSR cache for each dataset:
python make_labels_csv.py --dataset ../synthetic/<dataset-dir>
python ../build_csr_cache.py --dataset ../synthetic/<dataset-dir>
```

Brain data (D1-D4) ships under `data/brain/`. Network Repository graphs for Q3
are not shipped (~60 GiB); see `data/netrepo/README.md`.

### Q1 — clustering (Table 3)

```
python experiments/q1_clustering.py --dataset data/synthetic/unc_patterns_hard_10k
python experiments/q1_clustering.py --dataset data/synthetic/struct_prob_hard_100k \
    --gine-batch-size 16     # 100K-node graphs
```

### Q1 — brain classification (Table 4)

```
python experiments/q1_brain_classification.py           # all four datasets, RF-300
python experiments/q1_brain_classification.py --datasets D1 --n-repeats 2   # quick
```

### Q2 — competing methods (Table 5)

```
# Sweep k for the PW_k and MC-WL_k rows (paper uses 10,50,100,1000):
python experiments/q2_competing_methods.py --dataset data/synthetic/unc_patterns_hard_1k \
    --n-worlds 10,50,100,1000
# MC-WL is the unbiased Monte-Carlo PWS WL-kernel comparator (no Doc2Vec); it
# converges to the kernel Sketch-EWL approximates deterministically, so
# Sketch-EWL matching MC-WL at a fraction of the runtime is the headline result.
# URGE rows require the binaries in third_party/URGE/ (see its README);
# they are skipped automatically if absent.
```

### Q3 — scalability (Fig. 4, App. D)

```
# after preparing data/netrepo/uncertain_graphs_dataset/ (see its README)
python experiments/q3_scalability.py
```

### Appendix B — sensitivity (Fig. 5)

```
python experiments/sensitivity.py --dataset data/synthetic/unc_patterns_hard_10k
python experiments/sensitivity.py --brain-dataset D1
python experiments/plot_sensitivity.py     # combine sweeps -> sensitivity_sketch.pdf
```

### Appendix E — system optimizations (Figs. 6-8)

```
python experiments/system_optimizations.py --output-dir results/engineering_benchmark
python experiments/plot_system_optimizations.py
```

## Design notes

- **Standalone scripts.** Each experiment imports only from `sketch_ewl/`,
  `baselines/`, `data/`, and `experiments/common.py` — never from another
  experiment. The runtime monkey-patching used in the original code base
  (swapping `run_method` / `embed_fold` / the classifier factory) is gone; the
  patched code paths are now the only code paths.
- **Shared helpers live once** in `experiments/common.py` (`spherical_kmeans`,
  `eval_clustering`, `evaluate_fold`, dataset loaders).
- **Only paper methods/datasets are included.** Baselines and generator modes
  not reported in the paper were removed. No result artifacts are shipped.
