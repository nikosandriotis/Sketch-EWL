#!/usr/bin/env python3
"""
Generate the labels.csv that build_uncertain_graphs_csr_cache.py expects, from a
dataset that only has the space-separated labels.txt (``rel_path class_id
class_name``).

The CSR cache builder reads `file_path` and `n_nodes` from labels.csv; we also
fill the rest of the reference schema (graph_id, base_graph, group_id, class_id,
class_name, original_domain, n_nodes, n_edges, file_path) so downstream loaders
that read the CSV stay happy.

n_nodes / n_edges are computed from each edge-list file:
  * n_edges = number of edge rows
  * n_nodes = max node id seen (over both columns) + 1
This matches the n_nodes that from_probabilistic_edgelist_file infers when not
told otherwise.

Usage:
  python make_labels_csv.py --dataset <dir> --jobs 16
  python make_labels_csv.py --dataset <dir> --n-nodes 100000   # skip scan, force a fixed count
"""

import argparse
import csv
import multiprocessing as mp
from pathlib import Path

import numpy as np


def _scan_one(args):
    """Return (rel_path, n_nodes, n_edges) for one graph file."""
    dataset_dir, rel_path, forced_n_nodes = args
    fpath = Path(dataset_dir) / rel_path
    # Fast C-level parse of the first two integer columns.
    arr = np.loadtxt(fpath, usecols=(0, 1), dtype=np.int64, ndmin=2)
    n_edges = int(arr.shape[0])
    if forced_n_nodes is not None:
        n_nodes = int(forced_n_nodes)
    else:
        n_nodes = int(arr.max()) + 1 if n_edges else 0
    return rel_path, n_nodes, n_edges


def _read_labels_txt(labels_txt):
    """Yield (rel_path, class_id, class_name) from a space-separated labels.txt."""
    rows = []
    with open(labels_txt) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            rel_path = parts[0]
            class_id = int(parts[1])
            class_name = parts[2] if len(parts) > 2 else f"class_{class_id}"
            rows.append((rel_path, class_id, class_name))
    return rows


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--jobs", type=int, default=8,
                   help="parallel workers for scanning edge lists")
    p.add_argument("--n-nodes", type=int, default=None,
                   help="force a fixed n_nodes for all graphs (skips the per-file "
                        "max-id scan; use only if every graph has exactly this many nodes)")
    p.add_argument("--output", default=None, help="defaults to <dataset>/labels.csv")
    args = p.parse_args()

    dataset_dir = Path(args.dataset).resolve()
    labels_txt = dataset_dir / "labels.txt"
    if not labels_txt.exists():
        raise FileNotFoundError(f"No labels.txt in {dataset_dir}")
    out_path = Path(args.output) if args.output else dataset_dir / "labels.csv"

    label_rows = _read_labels_txt(labels_txt)
    print(f"{len(label_rows)} graphs from {labels_txt}")

    scan_args = [(str(dataset_dir), rp, args.n_nodes) for rp, _, _ in label_rows]
    if args.jobs > 1 and args.n_nodes is None:
        with mp.Pool(args.jobs) as pool:
            scanned = pool.map(_scan_one, scan_args, chunksize=4)
    else:
        scanned = [_scan_one(a) for a in scan_args]
    sizes = {rp: (nn, ne) for rp, nn, ne in scanned}

    domain = dataset_dir.name
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["graph_id", "base_graph", "group_id", "class_id",
                    "class_name", "original_domain", "n_nodes", "n_edges",
                    "file_path"])
        for rel_path, class_id, class_name in label_rows:
            n_nodes, n_edges = sizes[rel_path]
            stem = Path(rel_path).stem
            w.writerow([rel_path, stem, stem, class_id, class_name, domain,
                        n_nodes, n_edges, rel_path])

    nn_vals = [sizes[rp][0] for rp, _, _ in label_rows]
    print(f"Wrote {out_path}")
    print(f"  n_nodes: min={min(nn_vals)} max={max(nn_vals)}")


if __name__ == "__main__":
    main()
