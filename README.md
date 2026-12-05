# E-WL: Sampling-Free Uncertain Graph Embeddings

Official code and data for the paper

> **E-WL: Sampling-Free Uncertain Graph Embeddings**
> Nikolaos Andriotis (National Technical University of Athens),
> Dimitrios Tsoumakos (National Technical University of Athens),
> Arijit Khan (Bowling Green State University),
> Yllka Velaj (University of Vienna).
> *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)*, San Jose, CA, USA, August 1–5, 2027.

Paper (ACM DL): [doi:10.1145/3862868.3871276](https://doi.org/10.1145/3862868.3871276) · Extended version with full proofs and additional experiments: [arXiv:2612.03503](https://arxiv.org/abs/2612.03503)

## Overview

Sketch-EWL embeds an entire uncertain (probabilistic) graph into a fixed-length
vector with **no possible-world enumeration, no training, and no sampling**. Its
two stages are both deterministic:

1. **Expected-WL (E-WL)**: a probabilistic Weisfeiler–Lehman refinement that
   colours each node by the closed-form **mean and variance** of its
   neighbourhood label counts (the exact first two possible-world moments,
   computed in `O(T·|E|)` time), then bins and hashes them into a token.
2. **Count-sketch encoder**: a fixed, data-independent signed count-sketch that
   compresses the E-WL token multiset into a `d`-dimensional vector, independently
   per graph. Because the sketch is linear, E-WL's guarantees carry over to the
   final embedding.

## Repository structure

```
Sketch-EWL/
├── sketch_ewl/                       core package (our method)
│   ├── wl.py                           E-WL (Algorithm 1) + standard WL
│   ├── encoder.py                      count-sketch encoder: Sketch-EWL / Sketch-EWL_mu
│   ├── sketch_wl.py                    Sketch-WL (deterministic WL + our count-sketch)
│   ├── graph.py                        CSRGraph container + converters
│   ├── io.py                           probabilistic edge-list loader
│   └── parallel.py                     order-preserving parallel encoding
├── baselines/                        baselines of Tables 3-5
│   ├── graph2vec.py                    Graph2Vec (deterministic WL + Doc2Vec)
│   ├── gine.py, gine_moment.py         GINE, GINE-moment
│   ├── infograph.py, infograph_moment.py   InfoGraph (IG), IG-moment
│   ├── pna.py                          GINE+PNA (PyG PNAConv)
│   └── pyg_convert.py                  CSR -> PyG conversion
├── data/
│   ├── csr_io.py, build_csr_cache.py   loader index + CSR memmap cache
│   ├── synthetic/
│   │   ├── generate_clustering_datasets.py   Unc_Patterns + Struct_Prob generator
│   │   ├── make_labels_csv.py               labels.txt -> labels.csv (loader index)
│   │   ├── unc_patterns_1K/                 shipped (Table 5)
│   │   └── unc_patterns_10K/                shipped (Table 3, Fig. 4a)
│   ├── brain/                          D1-D4 brain networks (see data/brain/README.md)
│   └── netrepo/                        Network Repository preparation (see its README)
├── third_party/URGE/README.md        how to plug in the URGE binaries (Table 5)
└── experiments/
    ├── common.py                       shared paths, loaders, evaluation
    ├── q1_clustering.py                Table 3, Table 8
    ├── q1_brain_classification.py      Table 4, Table 7, LOSO
    ├── brain_stats.py                  Table 4 confidence intervals (corrected t-test)
    ├── q2_competing_methods.py         Table 5
    ├── q3_scalability.py               Fig. 3
    ├── sensitivity.py, plot_sensitivity.py   Fig. 4
    └── correlated_edges_variance.py    Table 6
```

## Installation

Python 3.9 (the paper's environment):

```
pip install -r requirements.txt
```

This installs everything needed for all experiments, including the GNN
baselines. Two external resources are set up separately and are needed for one
experiment each: the **URGE** binaries for the URGE rows of Table 5
(`third_party/URGE/README.md`) and the **Network Repository** graphs for Fig. 3
(`data/netrepo/README.md`).

## Data

**Shipped:** `data/synthetic/unc_patterns_1K`, `data/synthetic/unc_patterns_10K`,
and the four brain datasets D1-D4 under `data/brain/` (the D3/D4 `.mat` file is
stored with Git LFS; run `git lfs pull` after cloning).

**Regenerated** with the shipped generator (seed 42; run from the repository root):

```
G=data/synthetic/generate_clustering_datasets.py
# Table 3: Unc_Patterns 100K, Struct_Prob 10K and 100K
python $G --dataset-type unc_patterns_hard --n-nodes 100000 --graphs-per-class 30 --class-sep 0.6 --output-dir data/synthetic/unc_patterns_100K
python $G --dataset-type struct_prob_hard  --n-nodes 10000  --graphs-per-class 50 --class-sep 0.6 --output-dir data/synthetic/struct_prob_10K
python $G --dataset-type struct_prob_hard  --n-nodes 100000 --graphs-per-class 30 --class-sep 0.6 --output-dir data/synthetic/struct_prob_100K
# Table 8: 200- and 500-node graphs
for n in 200 500; do
  python $G --dataset-type unc_patterns_hard --n-nodes $n --graphs-per-class 50 --class-sep 0.6 --output-dir data/synthetic/unc_patterns_$n
  python $G --dataset-type struct_prob_hard  --n-nodes $n --graphs-per-class 50 --class-sep 0.6 --output-dir data/synthetic/struct_prob_$n
done
```

Table 5 and Fig. 4a read the datasets through a `labels.csv` index (and, for
Table 5, a CSR cache). Build them once:

```
python data/synthetic/make_labels_csv.py --dataset data/synthetic/unc_patterns_1K
python data/build_csr_cache.py           --dataset data/synthetic/unc_patterns_1K
python data/synthetic/make_labels_csv.py --dataset data/synthetic/unc_patterns_10K
```

## Reproducing the paper

All commands run from the repository root. Default hyperparameters are the
paper's (synthetic: `T=3, N_bin=16, d=128`; brain: `T=1, N_bin=32, d=256` with a
300-tree random forest).

| Result | Script |
|---|---|
| Table 3: clustering | `experiments/q1_clustering.py` |
| Table 4: brain classification, CIs, LOSO | `experiments/q1_brain_classification.py`, `experiments/brain_stats.py` |
| Table 5: sampling and URGE baselines | `experiments/q2_competing_methods.py` |
| Fig. 3: scalability on 137 Network Repository graphs | `experiments/q3_scalability.py` |
| Fig. 4: sensitivity to `N_bin` and `d` | `experiments/sensitivity.py`, `experiments/plot_sensitivity.py` |
| Table 6: correlated edges | `experiments/correlated_edges_variance.py` |
| Table 7: edge threshold | `experiments/q1_brain_classification.py --threshold` |
| Table 8: graph size | `experiments/q1_clustering.py` |

### Table 3: unsupervised clustering

```
D=data/synthetic/unc_patterns_10K        # also unc_patterns_100K, struct_prob_10K, struct_prob_100K
# WL-based methods and GINE+PNA (5 seeds, 100 epochs)
python experiments/q1_clustering.py --dataset $D --device cuda \
    --methods Graph2Vec,Sketch-WL,Sketch-EWL-mu,Sketch-EWL,GINE-PNA --output-dir results/clustering/base
# Other GNNs: 200 epochs at two learning rates, 3 seeds; Table 3 reports the better run by ARI
for lr in 0.001 0.004; do
  python experiments/q1_clustering.py --dataset $D --device cuda \
      --methods GINE,InfoGraph,GINE-moment,IG-moment --n-seeds 3 --gine-epochs 200 --gine-lr $lr \
      --output-dir results/clustering/gnn_lr$lr
done
```

For the 100K-node datasets add `--gine-batch-size 16 --pna-batch-size 16`.

### Table 4: brain classification

```
python experiments/q1_brain_classification.py --output results/brain_t0.2       # 5-fold x 10 repeats, all 9 methods
python experiments/brain_stats.py --folds results/brain_t0.2/fold_results.csv  # CI rows (Nadeau-Bengio + Benjamini-Hochberg)
# Leave-one-subject-out (text): D1 has 26 subjects, D2 has 23
python experiments/q1_brain_classification.py --group-by-subject --datasets D1 --n-splits 26 --n-repeats 1 \
    --methods Sketch-WL Sketch-EWL-mu Sketch-EWL --output results/brain_loso_D1
python experiments/q1_brain_classification.py --group-by-subject --datasets D2 --n-splits 23 --n-repeats 1 \
    --methods Sketch-WL Sketch-EWL-mu Sketch-EWL --output results/brain_loso_D2
```

### Table 5: comparison with sampling and URGE

```
python experiments/q2_competing_methods.py --dataset data/synthetic/unc_patterns_1K --n-worlds 10,50,100 \
    --output-dir results/q2
# PW-Sketch-WL (text), also at k=1000
python experiments/q2_competing_methods.py --dataset data/synthetic/unc_patterns_1K --methods PW-Sketch-WL \
    --n-worlds 10,50,100,1000 --output-dir results/q2_pw_sketch
```

The URGE rows run only when the binaries are in `third_party/URGE/` and are skipped
otherwise. PW<sub>1000</sub> (Graph2Vec per world) was run on a single fold with
100 Doc2Vec epochs because of its cost (about 92,000 s).

### Fig. 3: scalability

Prepare the graphs as described in `data/netrepo/README.md`, then

```
python data/build_csr_cache.py --dataset data/netrepo/uncertain_graphs_dataset --skip-existing
python experiments/q3_scalability.py              # writes experiments/results/ and experiments/plots/
python experiments/q3_scalability.py --plot-only  # re-plot from the saved CSV
```

### Fig. 4: hyperparameter sensitivity

```
python experiments/sensitivity.py --dataset data/synthetic/unc_patterns_10K --output-dir results_sensitivity_sketch/synthetic
for d in D1 D2 D3 D4; do
  python experiments/sensitivity.py --brain-dataset $d --wl-iterations 1 --output-dir results_sensitivity_sketch/brain_$d
done
python experiments/plot_sensitivity.py --out sensitivity_sketch.pdf
```

### Table 6: correlated edges

```
python experiments/correlated_edges_variance.py    # 10 graphs per dataset, 2,000 sampled worlds
```

### Table 7: edge threshold

```
for t in 0 0.1 0.3; do
  python experiments/q1_brain_classification.py --threshold $t \
      --methods Graph2Vec Sketch-WL Sketch-EWL-mu Sketch-EWL --output results/brain_t$t
done
```

The `tau=0.2` column is the Table 4 run.

### Table 8: graph size

```
for D in unc_patterns_200 unc_patterns_500 struct_prob_200 struct_prob_500; do
  python experiments/q1_clustering.py --dataset data/synthetic/$D \
      --methods Graph2Vec,Sketch-WL,Sketch-EWL-mu,Sketch-EWL --output-dir results/small/$D
done
```

### Notes on reproducibility

- The E-WL and count-sketch embeddings are deterministic. Graph2Vec trains Doc2Vec
  with several worker threads, so its numbers can vary slightly between runs.
- GINE+PNA uses PyTorch Geometric's built-in `PNAConv`.
- The Network Repository graphs (about 60 GiB) are not shipped.
- Full proofs and the experiments that appear only in the
  [extended version](https://arxiv.org/abs/2612.03503) are not part of this repository.

## Citing the work

If you find this software useful, please acknowledge its usage by citing

> Nikolaos Andriotis, Dimitrios Tsoumakos, Arijit Khan, Yllka Velaj.
> *E-WL: Sampling-Free Uncertain Graph Embeddings*. In Proceedings of the 33rd
> ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27),
> August 1–5, 2027, San Jose, CA, USA. ACM.
> https://doi.org/10.1145/3862868.3871276

```bibtex
@inproceedings{andriotis2027ewl,
  author    = {Nikolaos Andriotis and Dimitrios Tsoumakos and Arijit Khan and Yllka Velaj},
  title     = {{E-WL}: Sampling-Free Uncertain Graph Embeddings},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871276}
}
```

The extended version, with full proofs and additional experiments, is on arXiv:

```bibtex
@misc{andriotis2026ewlsamplingfreeuncertaingraph,
  title         = {{E-WL}: Sampling-Free Uncertain Graph Embeddings},
  author        = {Nikolaos Andriotis and Dimitrios Tsoumakos and Arijit Khan and Yllka Velaj},
  year          = {2026},
  eprint        = {2612.03503},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.03503}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The brain datasets are
redistributed under their original CC BY 4.0 licences; see `data/brain/README.md`
for the sources to cite.

## Contact

Nikolaos Andriotis: nandriotis@mail.ntua.gr
