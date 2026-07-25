"""Sketch-WL: deterministic-WL tokens pooled with a count-sketch.

This is the count-sketch analogue of Graph2Vec — it fills the
(deterministic WL x count-sketch) cell of the comparison grid, so that:

    Graph2Vec ↔ Sketch-WL   isolates the POOLER (Doc2Vec vs count-sketch),
                            holding the WL front-end = deterministic WL
    Sketch-WL ↔ Sketch-EWL  isolates the WL FRONT-END (deterministic vs
                            Expected-WL), holding the pooler = count-sketch

It uses the IDENTICAL deterministic-WL tokens Graph2Vec emits
(``DeterministicWLHashing.get_graph_features()``, which ignores edge
probabilities) and the SAME signed count-sketch hash the Sketch-EWL encoder
uses (``sketch_ewl.encoder.CountSketchHash``). Deterministic and training-free:
fit and infer apply the same fixed map, so it is inductive by construction with
no train/test leakage.

API-compatible (fit / get_embedding / infer / encode_many) with the other
baselines, so it slots into any of the Q1 experiment harnesses.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .graph import CSRGraph, to_csr_graph
from .wl import DeterministicWLHashing

from .encoder import CountSketchHash


class SketchWL:
    """Deterministic WL + count-sketch pooling (count-sketch Graph2Vec)."""

    def __init__(
        self,
        *,
        wl_iterations: int,
        dimensions: int = 128,
        hash_seed: int = 0,
    ) -> None:
        self.wl_iterations = int(wl_iterations)
        self.dimensions = int(dimensions)
        self.hash_seed = int(hash_seed)
        self.hasher = CountSketchHash(d=self.dimensions, seed=self.hash_seed)
        self._embedding: Optional[np.ndarray] = None

    def _encode(self, graph) -> np.ndarray:
        # Brain graphs arrive as dicts; everything else is already CSR.
        g = graph if isinstance(graph, CSRGraph) else to_csr_graph(graph)
        tokens = DeterministicWLHashing(
            graph=g, wl_iterations=self.wl_iterations,
        ).get_graph_features()
        sketch = np.zeros(self.dimensions, dtype=np.float64)
        for token in tokens:
            bucket, sign = self.hasher.bucket_sign(token)
            sketch[bucket] += sign
        return sketch

    def encode_many(self, graphs: List) -> np.ndarray:
        return np.stack([self._encode(g) for g in graphs], axis=0)

    def fit(self, graphs) -> None:
        self._embedding = self.encode_many(list(graphs))

    def get_embedding(self) -> np.ndarray:
        return self._embedding

    def infer(self, graphs) -> np.ndarray:
        return self.encode_many(list(graphs))
