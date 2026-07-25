# Brain Network Classification Benchmark (paper Table 4)

Real-world uncertain-graph data for the Q1 supervised-classification experiment,
run by `experiments/q1_brain_classification.py`. Edge probabilities are read
directly from the imaging (not injected).

## Datasets

| Paper ID | Task | n | Nodes | Modality | Cohort |
|----------|------|---|-------|----------|--------|
| D1 | Awake vs propofol deep sedation | 52 | 400 | FC | propofol anesthesia cohort |
| D2 | Awake vs propofol general anesthesia | 46 | 400 | FC | propofol anesthesia cohort |
| D3 | Control vs schizophrenia | 54 | 234 | FC | schizophrenia (DSI) cohort |
| D4 | Control vs schizophrenia | 54 | 463 | SC gFA | schizophrenia (DSI) cohort |

**FC** = Functional Connectivity: edge probability = |Pearson correlation|.
**SC gFA** = Structural Connectivity: edge probability = gFA / max(gFA) per subject.
All edges with probability < 0.2 are removed (Rubinov & Sporns thresholding).

For the exact citations, see the paper's bibliography — Table 2 attributes D1/D2
and D3/D4 to two independent cohorts. Reconcile the author/source names here with
those citation keys before release (see note at the bottom).

## Directory structure

```
data/brain/
├── README.md
├── data/
│   ├── D1_propofol_sedation/       # 52 *_FC.1D files (400x400 FC matrices)
│   ├── D2_propofol_anesthesia/     # 46 *_FC.1D files (400x400 FC matrices)
│   └── D3_D4_schizophrenia/
│       ├── 27_SCHZ_CTRL_dataset.mat   # HDF5 / MATLAB v7.3 (27 ctrl + 27 schz)
│       └── brain.py                    # standalone .mat inspector (NOT used by the pipeline)
└── edgelists/                      # precomputed per-subject edge lists (D1-D4),
                                    # shipped for convenience; the experiment builds
                                    # graphs from the .1D / .mat sources directly
```

The loaders (`load_d1`, `load_d2`, `load_d3_d4` in
`experiments/q1_brain_classification.py`) read the `.1D` and `.mat` sources with
`numpy` / `h5py` and construct the uncertain graphs on the fly.

## Requirements

Install the repo requirements (`pip install -r requirements.txt` at the root).
The count-sketch and Graph2Vec methods run with the core dependencies; the GNN
baselines (`baselines/gine.py`, `baselines/infograph.py`, `baselines/pna.py`,
and their `-moment` variants) additionally need `torch` + `torch_geometric`.

## Running

Run from the repository root:

```bash
# Full run: all 4 datasets, 9 methods, 5-fold x 10-repeat CV (paper Table 4)
python experiments/q1_brain_classification.py

# Quick test (one dataset, fewer repeats)
python experiments/q1_brain_classification.py --datasets D1 --n-repeats 2

# Subset of methods / custom output
python experiments/q1_brain_classification.py --methods Sketch-EWL Graph2Vec --output my_results
```

## Output

Results are saved to `results/q1_brain_classification/` (or `--output`):

- `summary.csv` — accuracy and AUC (mean +/- std) per method per dataset
- `fold_results.csv` — per-fold metrics for all 50 CV folds
- `significance.csv` — paired Wilcoxon signed-rank test (Sketch-EWL vs each baseline)
- `summary.json` — same as summary.csv in JSON

## Protocol

1. Fully **inductive**: each method fits on the training fold only and infers the
   held-out graphs (the count-sketch encoders are deterministic and training-free,
   so fit == infer; no held-out graph influences any embedding).
2. 5-fold stratified CV repeated 10 times (50 folds).
3. Downstream classifier: **random forest, 300 trees** (`--classifier rf`, the
   default). Other classifiers are selectable via `--classifier`.
4. Significance: paired Wilcoxon signed-rank test on per-fold accuracy,
   Sketch-EWL vs each baseline.

## Sketch-EWL operating point (paper Sec. 4.1.4)

Chosen a priori (not tuned per dataset):

| Parameter | Value |
|-----------|-------|
| WL iterations `T` | 1 |
| Bins `N_bin` | 32 |
| Count-sketch dimension `d` | 256 |

The Graph2Vec baseline shares the same WL configuration; its Doc2Vec settings
(100 epochs, min token count 3) apply to that baseline only, not to Sketch-EWL.

---

**Note (to reconcile before release):** the author/source names for the cohorts
in an earlier version of this file did not match the citation keys in the paper's
Table 2 (e.g. which cohort is attributed to which reference). The task, subject
count, node count, and modality columns above are correct and match the loaders;
please align the *Cohort/Source* attribution with the paper's bibliography.
