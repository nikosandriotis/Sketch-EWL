# Brain networks (paper Tables 2, 4, 6 and 7)

Real-world uncertain graphs for the supervised-classification experiments, run by
`experiments/q1_brain_classification.py`. Edge probabilities come from the
imaging (they are not injected).

## Datasets and sources

| Paper ID | Task | n | Nodes | Modality | Source |
|----------|------|---|-------|----------|--------|
| D1 | Awake vs propofol sedation | 52 | 400 | FC | Huang (2022) |
| D2 | Awake vs propofol general anesthesia | 46 | 400 | FC | Huang (2022) |
| D3 | Control vs schizophrenia | 54 | 234 | FC | Vohryzek et al. (2020) |
| D4 | Control vs schizophrenia | 54 | 463 | SC (gFA) | Vohryzek et al. (2020) |

- **FC** (functional connectivity): edge probability = |Pearson correlation|.
- **SC gFA** (structural connectivity): edge probability = gFA / max(gFA) per subject.
- Edges with probability below 0.2 are removed by default (Rubinov & Sporns, 2010);
  `--threshold` changes this (Table 7).

Both source datasets are published on Zenodo under the
**Creative Commons Attribution 4.0 International (CC BY 4.0)** licence and are
redistributed here under the same licence. If you use them, please cite the
original datasets:

- Zirui Huang. *Brain functional connectivity data in anesthetized participants
  and patients with neuropathological or psychiatric diagnoses.* Zenodo, 2022.
  https://doi.org/10.5281/zenodo.6955280 (D1, D2)
- Jakub Vohryzek, Yasser Aleman-Gomez, Alessandra Griffa, Jeni Raoul, Martine
  Cleusix, Philipp S. Baumann, Philippe Conus, Kim Do Cuenod, Patric Hagmann.
  *Structural and functional connectomes from 27 schizophrenic patients and 27
  matched healthy adults.* Zenodo, 2020. https://doi.org/10.5281/zenodo.3758534
  (D3, D4)

## Directory structure

```
data/brain/
├── README.md
├── data/
│   ├── D1_propofol_sedation/       # 52 *_FC.1D files (400x400 FC matrices)
│   ├── D2_propofol_anesthesia/     # 46 *_FC.1D files (400x400 FC matrices)
│   └── D3_D4_schizophrenia/
│       ├── 27_SCHZ_CTRL_dataset.mat   # MATLAB v7.3 / HDF5 (27 ctrl + 27 schz), Git LFS
│       └── brain.py                    # standalone .mat inspector (not used by the pipeline)
└── edgelists/                      # per-subject edge lists (D1-D4), shipped for
                                    # convenience; the experiments build the graphs
                                    # from the .1D / .mat sources directly
```

The `.mat` file is stored with Git LFS: run `git lfs pull` after cloning.
The loaders (`load_d1`, `load_d2`, `load_d3_d4` in
`experiments/q1_brain_classification.py`) read the `.1D` and `.mat` sources with
`numpy` / `h5py` and build the uncertain graphs on the fly.

## Running

From the repository root:

```bash
# Table 4: all four datasets, 9 methods, 5-fold x 10-repeat CV
python experiments/q1_brain_classification.py --output results/brain_t0.2
# Table 4 CI rows: corrected resampled t-test (Nadeau & Bengio) + Benjamini-Hochberg
python experiments/brain_stats.py --folds results/brain_t0.2/fold_results.csv

# Table 7: edge threshold
python experiments/q1_brain_classification.py --threshold 0.1 \
    --methods Graph2Vec Sketch-WL Sketch-EWL-mu Sketch-EWL --output results/brain_t0.1

# Leave-one-subject-out on D1 (26 subjects); for D2 use --datasets D2 --n-splits 23
python experiments/q1_brain_classification.py --group-by-subject --datasets D1 \
    --n-splits 26 --n-repeats 1 --methods Sketch-WL Sketch-EWL-mu Sketch-EWL

# Quick test (one dataset, fewer repeats)
python experiments/q1_brain_classification.py --datasets D1 --n-repeats 2
```

## Output

Results are saved to `results/q1_brain_classification/` (or `--output`):

- `summary.csv`: accuracy and AUC (mean +/- std) per method per dataset
- `fold_results.csv`: per-fold metrics for all CV folds (input of `brain_stats.py`)
- `significance.csv`: paired Wilcoxon signed-rank test (Sketch-EWL vs each baseline)
- `summary.json`: the same as `summary.csv`, in JSON

## Protocol

1. Fully **inductive**: each method fits on the training fold only and infers the
   held-out graphs (the count-sketch encoders are deterministic and training-free,
   so no held-out graph influences any embedding).
2. 5-fold stratified CV repeated 10 times (50 folds).
3. Downstream classifier: **random forest, 300 trees** (`--classifier rf`, the
   default).
4. The paper's confidence intervals and significance use the corrected resampled
   t-test over the 50 folds, with Benjamini-Hochberg correction within each family
   of four datasets (`experiments/brain_stats.py`).

## Sketch-EWL operating point (paper Sec. 4.1.3)

Set a priori, not tuned per dataset:

| Parameter | Value |
|-----------|-------|
| WL iterations `T` | 1 |
| Bins `N_bin` | 32 |
| Count-sketch dimension `d` | 256 |

The Graph2Vec baseline shares the same WL configuration; its Doc2Vec settings
(100 epochs, min token count 3) apply to that baseline only.
