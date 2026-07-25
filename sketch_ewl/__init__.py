"""Sketch-EWL core package.

Implements the full pipeline of the paper:

- ``wl``:        E-WL (``ExpectedWLHashing``, Algorithm 1) and standard WL
                 (``DeterministicWLHashing``) token extractors.
- ``encoder``:   the deterministic count-sketch encoder (``StaticESWLEncoder``)
                 = Sketch-EWL (``use_variance=True``) / Sketch-EWL_mu
                 (``use_variance=False``), plus ``CountSketchHash``.
- ``sketch_wl``: ``SketchWL`` = the Sketch-WL baseline (deterministic WL
                 tokens + the same count-sketch pooler).
- ``graph``:     CSR graph container and converters.
- ``parallel``:  order-preserving across-graph parallel encoding.
"""

from .graph import CSRGraph, GraphInput, from_edge_index, to_csr_graph
from .io import from_probabilistic_edgelist_file
from .wl import ExpectedWLHashing, DeterministicWLHashing, make_bin_edges
from .encoder import StaticESWLEncoder, CountSketchHash
from .sketch_wl import SketchWL
from .parallel import parallel_encode

__all__ = [
    "CSRGraph",
    "CountSketchHash",
    "DeterministicWLHashing",
    "ExpectedWLHashing",
    "GraphInput",
    "SketchWL",
    "StaticESWLEncoder",
    "from_edge_index",
    "from_probabilistic_edgelist_file",
    "make_bin_edges",
    "parallel_encode",
    "to_csr_graph",
]
