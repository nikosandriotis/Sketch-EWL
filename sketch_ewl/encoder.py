"""Expected-Sketch Weisfeiler-Lehman (ES-WL) encoder — static implementation.

This module realizes the count-sketch encoder (Sketch-EWL). For each (node, layer) 
we count-sketch a *single* deterministic WL token string (exactly the tokens ``ExpectedWLHashing`` emits): 
signed feature hashing on the E-WL tokens, PWS-aware through the expected moments E-WL already
computes. ``use_variance=True`` is Sketch-EWL; ``use_variance=False`` is the
mean-only ablation Sketch-EWL_mu.

The graph embedding is sum-pooled over (node, layer):

    φ̃(G) := Σ_v Σ_ℓ φ̃_{v,ℓ}(G)        ∈ ℝ^d

A small Charikar-Chen-Farach-Colton-style count-sketch is used as the hash:
each token string deterministically maps to a (bucket, sign) pair via blake2b.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .graph import CSRGraph
from .wl import ExpectedWLHashing


# --------------------------------------------------------------------------- hash

@dataclass(frozen=True)
class CountSketchHash:
    """Deterministic Charikar-style count-sketch hash family.

    ``bucket(s) = int(blake2b(s, key=k_bucket)) mod d``
    ``sign(s)   = +1 if int(blake2b(s, key=k_sign)) & 1 else -1``
    """
    d: int
    seed: int = 0

    def _bucket_key(self) -> bytes:
        return (f"esw-bucket-{self.seed}").encode()

    def _sign_key(self) -> bytes:
        return (f"esw-sign-{self.seed}").encode()

    def bucket_sign(self, token: str) -> tuple:
        bh = hashlib.blake2b(
            token.encode(), key=self._bucket_key(), digest_size=8,
        ).digest()
        sh = hashlib.blake2b(
            token.encode(), key=self._sign_key(), digest_size=8,
        ).digest()
        bucket = int.from_bytes(bh, "little") % self.d
        sign = +1 if (sh[0] & 1) else -1
        return bucket, sign


# --------------------------------------------------------------------------- ES-WL

class StaticESWLEncoder:
    """Static ES-WL encoder: count-sketch over the E-WL tokens.

    Calls ``ExpectedWLHashing`` to obtain the deterministic WL token string for
    each (node, layer), then sum-pools their signed feature hashes.

    ``use_variance=True`` is Sketch-EWL; ``use_variance=False`` is the mean-only
    ablation Sketch-EWL_mu.
    """

    def __init__(
        self,
        *,
        wl_iterations: int,
        num_bins: int,
        use_variance: bool,
        degree_mu_edges: np.ndarray,
        degree_unc_edges: Optional[np.ndarray],
        mass_mu_edges: List[np.ndarray],
        mass_unc_edges: Optional[List[np.ndarray]],
        dimensions: int = 256,
        hash_seed: int = 0,
        use_sparse: bool = False,
    ) -> None:
        self.wl_iterations = int(wl_iterations)
        self.num_bins = int(num_bins)
        self.use_variance = bool(use_variance)
        self.degree_mu_edges = degree_mu_edges
        self.degree_unc_edges = degree_unc_edges
        self.mass_mu_edges = mass_mu_edges
        self.mass_unc_edges = mass_unc_edges
        self.dimensions = int(dimensions)
        self.use_sparse = bool(use_sparse)
        self.hasher = CountSketchHash(d=self.dimensions, seed=hash_seed)

    def encode(self, graph: CSRGraph) -> np.ndarray:
        """Sum-pool signed-feature-hashes of the deterministic E-WL tokens."""
        h = ExpectedWLHashing(
            graph=graph,
            wl_iterations=self.wl_iterations,
            num_bins=self.num_bins,
            use_variance=self.use_variance,
            degree_mu_edges=self.degree_mu_edges,
            degree_unc_edges=self.degree_unc_edges if self.use_variance else None,
            mass_mu_edges=self.mass_mu_edges,
            mass_unc_edges=self.mass_unc_edges if self.use_variance else None,
            use_sparse=self.use_sparse,
        )
        sketch = np.zeros(self.dimensions, dtype=np.float64)
        # `extracted[v]` is the list of WL tokens for node v across layers 0..T.
        for per_node_tokens in h.extracted:
            for token in per_node_tokens:
                bucket, sign = self.hasher.bucket_sign(token)
                sketch[bucket] += sign
        return sketch

    def encode_many(self, graphs: List[CSRGraph]) -> np.ndarray:
        return np.stack([self.encode(g) for g in graphs], axis=0)
