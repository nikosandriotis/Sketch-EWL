"""
Generate the two synthetic clustering benchmarks used in the paper (Table 2).

Unc_Patterns (``unc_patterns_hard``): 5 classes, fixed BA topology, classes
differ ONLY in the edge-probability shape (low-/high-entropy Beta, bimodal,
U[0.3,0.7], U[0.1,0.9]). Four of the five shapes share mean p ~ 0.5, so classes
separate by variance/shape, not mean. Topology depends on the graph index only,
so graph i is identical across classes — topology carries zero class signal.

Struct_Prob (``struct_prob_hard``): the same 5 probability shapes crossed with
3 topologies (BA, WS, Grid) = 15 classes.

Both shrink the class shapes toward a common U(0.1,0.9) reference by a factor
``class_sep`` (0.6 in the paper), which sets how much the classes overlap so the
task does not saturate.

Reproduce the paper datasets (Sec. 4.1.1; unc_patterns_1K and unc_patterns_10K
are shipped, the others are regenerated; see the README for the full list):
  # Unc_Patterns, 10K nodes, 50 graphs/class
  python generate_clustering_datasets.py --dataset-type unc_patterns_hard \
      --output-dir unc_patterns_10K --n-nodes 10000 \
      --class-sep 0.6 --graphs-per-class 50
  # Struct_Prob, 100K nodes, 30 graphs/combo
  python generate_clustering_datasets.py --dataset-type struct_prob_hard \
      --output-dir struct_prob_100K --n-nodes 100000 \
      --class-sep 0.6 --graphs-per-class 30
  # Q2 dataset: Unc_Patterns at 1K nodes, 50 graphs/class
  python generate_clustering_datasets.py --dataset-type unc_patterns_hard \
      --output-dir unc_patterns_1K --n-nodes 1000 \
      --class-sep 0.6 --graphs-per-class 50

After generation, build the loader index + CSR cache:
  python make_labels_csv.py --dataset <output-dir>
  python ../build_csr_cache.py --dataset <output-dir>
"""

import argparse
import hashlib
from pathlib import Path
from typing import Tuple

import numpy as np
import networkx as nx


# ── Probability shapes ──────────────────────────────────────────────────────

def _draw_class_prob(prob_class: int, rng: np.random.RandomState) -> float:
    """One edge-probability draw from the five Unc_Patterns class shapes."""
    if prob_class == 0:    # low_entropy: Beta extremes
        return float(rng.beta(9, 1) if rng.random() < 0.5 else rng.beta(1, 9))
    elif prob_class == 1:  # high_entropy: Beta(2,2)
        return float(rng.beta(2, 2))
    elif prob_class == 2:  # bimodal
        if rng.random() < 0.3:
            return float(rng.uniform(0.85, 0.95))
        return float(rng.uniform(0.05, 0.15))
    elif prob_class == 3:  # uniform_mid
        return float(rng.uniform(0.3, 0.7))
    elif prob_class == 4:  # uniform_wide
        return float(rng.uniform(0.1, 0.9))
    raise ValueError(f"Unknown prob_class: {prob_class}")


def assign_probabilities_hard_patterns(
    G: nx.Graph,
    prob_class: int,
    seed: int,
    class_sep: float = 0.6,
    noise: float = 0.0,
) -> nx.Graph:
    """Shrunken Unc_Patterns probabilities.

    Per edge:  p = class_sep * p_cls + (1 - class_sep) * p_common
                   + eps_uv,   clipped to [1e-3, 1 - 1e-3]
    where p_cls ~ the class shape, p_common ~ U(0.1, 0.9) (shared reference all
    classes shrink toward), and eps_uv ~ U(-noise, +noise) per edge (optional).

    class_sep=1, noise=0 recovers the original Unc_Patterns."""
    rng = np.random.RandomState(seed)

    for u, v in G.edges():
        if u == v:
            continue
        p_cls = _draw_class_prob(prob_class, rng)
        p_common = float(rng.uniform(0.1, 0.9))
        p = class_sep * p_cls + (1.0 - class_sep) * p_common
        if noise > 0.0:
            p += float(rng.uniform(-noise, noise))
        G[u][v]['prob'] = float(np.clip(p, 1e-3, 1.0 - 1e-3))

    G = add_self_loops(G)
    return G


# ── Dataset generators ──────────────────────────────────────────────────────

def generate_dataset_hard_patterns(
    output_dir: str,
    n_nodes: int = 1000,
    structure: str = 'BA',
    graphs_per_class: int = 50,
    class_sep: float = 0.6,
    noise: float = 0.0,
    seed: int = 42,
):
    """Unc_Patterns: 5 shape-classes on a fixed topology, shrunk toward a
    common U(0.1, 0.9) reference by ``class_sep`` so adjacent classes overlap.

    Topology seed depends on the graph index only, so graph i is identical
    across classes (topology carries zero class signal)."""
    if not (0.0 < class_sep <= 1.0):
        raise ValueError(f"--class-sep must be in (0, 1], got {class_sep}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prob_classes = [
        (0, 'low_entropy', 'Beta extremes'),
        (1, 'high_entropy', 'Beta(2,2) centered'),
        (2, 'bimodal', '30% high, 70% low'),
        (3, 'uniform_mid', 'Uniform [0.3, 0.7]'),
        (4, 'uniform_wide', 'Uniform [0.1, 0.9]'),
    ]

    print("=" * 70)
    print("Dataset Unc_Patterns: shrunken probability shapes")
    print("=" * 70)
    print(f"Structure: {structure} (identical per graph-index across classes)")
    print(f"Nodes per graph: {n_nodes}   Graphs/class: {graphs_per_class}   "
          f"Total: {len(prob_classes) * graphs_per_class}")
    print(f"class_sep = {class_sep}  (1.0 = un-shrunken; lower = classes closer)")
    print(f"per-edge noise = ±{noise}")
    print("=" * 70)
    print()

    labels = []
    for class_id, class_name, _ in prob_classes:
        class_dir = output_dir / f"class_{class_id:02d}_{class_name}"
        print(f"Generating class {class_id}: {class_name}")
        for i in range(graphs_per_class):
            # Topology: index-only seed -> identical across classes.
            struct_seed = make_seed("struct", str(seed), structure, str(i))
            prob_seed = make_seed(
                "prob", str(seed), "hard_patterns", class_name,
                f"{class_sep:.4f}", f"{noise:.4f}", str(i))

            if structure == 'BA':
                G = generate_ba(n_nodes, struct_seed)
            elif structure == 'WS':
                G = generate_ws(n_nodes, struct_seed)
            elif structure == 'Grid':
                G = generate_grid(n_nodes, struct_seed)
            else:
                raise ValueError(f"Unknown structure: {structure}")

            G = assign_probabilities_hard_patterns(
                G, class_id, prob_seed, class_sep=class_sep, noise=noise)

            filepath = class_dir / f"graph_{i:04d}.txt"
            save_graph_to_txt(G, filepath)
            labels.append((filepath.relative_to(output_dir),
                           class_id, class_name))

    labels_file = output_dir / "labels.txt"
    with open(labels_file, 'w') as f:
        f.write("# filepath class_id class_name\n")
        for rel_path, cid, cname in labels:
            f.write(f"{rel_path} {cid} {cname}\n")

    # Per-GRAPH mean spread is the overlap diagnostic (overlapping bands => hard).
    print("\nPer-graph realized mean p (mean ± std across graphs):")
    print("-" * 70)
    for class_id, class_name, _ in prob_classes:
        class_dir = output_dir / f"class_{class_id:02d}_{class_name}"
        gmeans, gstds = [], []
        for sf in sorted(class_dir.glob("*.txt"))[:20]:
            G = nx.read_edgelist(sf, data=(('prob', float),), nodetype=int)
            mp, sp = compute_prob_stats(G)
            gmeans.append(mp); gstds.append(sp)
        print(f"  {class_name:<15s} graph-mean {np.mean(gmeans):.3f} "
              f"± {np.std(gmeans):.3f}   graph-std {np.mean(gstds):.3f} "
              f"± {np.std(gstds):.3f}")

    print()
    print(f"Dataset saved to: {output_dir}")
    print(f"Labels file: {labels_file}")


def generate_dataset_struct_prob_hard(
    output_dir: str,
    n_nodes: int = 1000,
    graphs_per_combo: int = 30,
    class_sep: float = 0.6,
    noise: float = 0.0,
    seed: int = 42,
):
    """Struct_Prob: 3 topologies (BA, WS, Grid) x the 5 Unc_Patterns probability
    classes = 15 classes. Same probability machinery and class_sep knob as
    Unc_Patterns, crossed with structure, so the two benchmarks share one
    hardness mechanism."""
    if not (0.0 < class_sep <= 1.0):
        raise ValueError(f"--class-sep must be in (0, 1], got {class_sep}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    structures = ['BA', 'WS', 'Grid']
    prob_classes = [
        (0, 'low_entropy'), (1, 'high_entropy'), (2, 'bimodal'),
        (3, 'uniform_mid'), (4, 'uniform_wide'),
    ]

    print("=" * 70)
    print("Dataset Struct_Prob: 3 structures x 5 probability-shape classes")
    print("=" * 70)
    print(f"Structures: {structures}")
    print(f"Probability classes: shared with Unc_Patterns "
          f"(class_sep = {class_sep}, noise = ±{noise})")
    print(f"Nodes/graph: {n_nodes}   Graphs/combo: {graphs_per_combo}   "
          f"Total classes: {len(structures) * len(prob_classes)}   "
          f"Total graphs: {len(structures) * len(prob_classes) * graphs_per_combo}")
    print("=" * 70)
    print()

    labels = []
    class_id = 0
    for struct_name in structures:
        for prob_id, prob_name in prob_classes:
            class_name = f"{struct_name}_{prob_name}"
            class_dir = output_dir / f"class_{class_id:02d}_{class_name}"
            print(f"Generating class {class_id:2d}: {class_name}")
            for i in range(graphs_per_combo):
                struct_seed = make_seed("struct", str(seed), struct_name,
                                        str(i))
                prob_seed = make_seed(
                    "prob", str(seed), "struct_prob_hard", prob_name,
                    struct_name, f"{class_sep:.4f}", f"{noise:.4f}", str(i))

                if struct_name == 'BA':
                    G = generate_ba(n_nodes, struct_seed)
                elif struct_name == 'WS':
                    G = generate_ws(n_nodes, struct_seed)
                else:
                    G = generate_grid(n_nodes, struct_seed)

                G = assign_probabilities_hard_patterns(
                    G, prob_id, prob_seed, class_sep=class_sep, noise=noise)

                filepath = class_dir / f"graph_{i:04d}.txt"
                save_graph_to_txt(G, filepath)
                labels.append((filepath.relative_to(output_dir),
                               class_id, class_name))
            class_id += 1

    labels_file = output_dir / "labels.txt"
    with open(labels_file, 'w') as f:
        f.write("# filepath class_id class_name\n")
        for rel_path, cid, cname in labels:
            f.write(f"{rel_path} {cid} {cname}\n")

    print("\nPer-graph realized (mean p, std p) per class:")
    print("-" * 70)
    class_id = 0
    for struct_name in structures:
        for prob_id, prob_name in prob_classes:
            class_dir = output_dir / (
                f"class_{class_id:02d}_{struct_name}_{prob_name}")
            gmeans, gstds = [], []
            for sf in sorted(class_dir.glob("*.txt"))[:20]:
                G = nx.read_edgelist(sf, data=(('prob', float),),
                                     nodetype=int)
                mp, sp = compute_prob_stats(G)
                gmeans.append(mp); gstds.append(sp)
            print(f"  {struct_name}_{prob_name:<14s} "
                  f"mean {np.mean(gmeans):.3f} ± {np.std(gmeans):.3f}   "
                  f"std {np.mean(gstds):.3f} ± {np.std(gstds):.3f}")
            class_id += 1

    print()
    print(f"Dataset saved to: {output_dir}")
    print(f"Labels file: {labels_file}")


# ── Topology + IO helpers ───────────────────────────────────────────────────

def make_seed(*parts: str, mod: int = 2**32) -> int:
    h = hashlib.blake2b("|".join(parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % mod


def add_self_loops(G: nx.Graph, prob_attr: str = "prob") -> nx.Graph:
    for i in range(G.number_of_nodes()):
        if not G.has_edge(i, i):
            G.add_edge(i, i, **{prob_attr: 0.0})
    return G


def generate_ba(n_nodes: int, seed: int) -> nx.Graph:
    np.random.seed(seed)
    m = 2
    return nx.barabasi_albert_graph(n_nodes, m, seed=seed)


def generate_ws(n_nodes: int, seed: int) -> nx.Graph:
    np.random.seed(seed)
    k = 8
    p = 0.1
    if k % 2 == 1:
        k += 1
    return nx.watts_strogatz_graph(n_nodes, k, p, seed=seed)


def generate_grid(n_nodes: int, seed: int) -> nx.Graph:
    np.random.seed(seed)
    side = int(np.sqrt(n_nodes))
    while side * side < n_nodes:
        side += 1

    G = nx.grid_2d_graph(side, side)
    G = nx.convert_node_labels_to_integers(G)

    for i in range(side - 1):
        for j in range(side - 1):
            node = i * side + j
            diag = (i + 1) * side + (j + 1)
            if diag < n_nodes and node < n_nodes:
                G.add_edge(node, diag)

    while G.number_of_nodes() > n_nodes:
        G.remove_node(G.number_of_nodes() - 1)

    return G


def compute_prob_stats(G: nx.Graph) -> Tuple[float, float]:
    """Mean and std of edge probabilities (excluding self-loops)."""
    probs = [d['prob'] for u, v, d in G.edges(data=True) if u != v]
    return np.mean(probs), np.std(probs)


def save_graph_to_txt(G: nx.Graph, filepath: Path):
    """Save graph as ``source target probability`` per line."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        for u, v, data in G.edges(data=True):
            prob = data.get('prob', 1.0)
            f.write(f"{u} {v} {prob:.6f}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Generate the paper's two synthetic clustering benchmarks."
    )
    parser.add_argument(
        '--dataset-type', type=str, required=True,
        choices=['unc_patterns_hard', 'struct_prob_hard'],
        help='unc_patterns_hard = Unc_Patterns (5 classes, fixed topology); '
             'struct_prob_hard = Struct_Prob (15 classes, 3 topologies x 5 shapes).'
    )
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory')
    parser.add_argument('--n-nodes', type=int, default=1000,
                        help='Nodes per graph (paper uses 10000 and 100000; '
                             '1000 for the Q2 dataset).')
    parser.add_argument('--structure', type=str, default='BA',
                        choices=['BA', 'WS', 'Grid'],
                        help='Fixed topology for unc_patterns_hard (paper: BA).')
    parser.add_argument('--graphs-per-class', type=int, default=50,
                        help='Graphs per class/combo (paper: 50 at 10K, 30 at 100K).')
    parser.add_argument('--class-sep', type=float, default=0.6,
                        help='Shrinkage toward the common U(0.1,0.9) reference. '
                             '1.0 = un-shrunken; paper uses 0.6.')
    parser.add_argument('--noise', type=float, default=0.0,
                        help='Half-width of independent per-edge additive noise.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()

    if args.dataset_type == 'unc_patterns_hard':
        generate_dataset_hard_patterns(
            output_dir=args.output_dir,
            n_nodes=args.n_nodes,
            structure=args.structure,
            graphs_per_class=args.graphs_per_class,
            class_sep=args.class_sep,
            noise=args.noise,
            seed=args.seed,
        )
    elif args.dataset_type == 'struct_prob_hard':
        generate_dataset_struct_prob_hard(
            output_dir=args.output_dir,
            n_nodes=args.n_nodes,
            graphs_per_combo=args.graphs_per_class,
            class_sep=args.class_sep,
            noise=args.noise,
            seed=args.seed,
        )


if __name__ == '__main__':
    main()
