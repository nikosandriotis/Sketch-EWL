from __future__ import annotations

from os import PathLike
from typing import Union

import numpy as np

from .graph import CSRGraph, from_edge_index


def from_probabilistic_edgelist_file(
    path: Union[str, PathLike[str]],
) -> CSRGraph:
    """Load an uncertain graph from a text file with ``src dst probability`` rows."""
    src, dst, prob = [], [], []
    max_node = -1

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            s, d, p = int(parts[0]), int(parts[1]), float(parts[2])
            src.append(s)
            dst.append(d)
            prob.append(p)
            max_node = max(max_node, s, d)

    return from_edge_index(
        n_nodes=max_node + 1,
        src=np.array(src, dtype=np.int64),
        dst=np.array(dst, dtype=np.int64),
        edge_attributes={"prob": np.array(prob, dtype=np.float64)},
    )
