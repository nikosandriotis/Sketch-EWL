"""Graph2Vec: the deterministic-WL + Doc2Vec whole-graph baseline (Table 3-4)."""

from __future__ import annotations

import random
import time
from typing import Iterable, List

import numpy as np
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

from sketch_ewl.graph import CSRGraph, to_csr_graph
from sketch_ewl.wl import DeterministicWLHashing


class Graph2Vec:
    """Standard Graph2Vec baseline using deterministic WL (binary edges)."""

    def __init__(
        self,
        wl_iterations: int = 2,
        dimensions: int = 128,
        epochs: int = 10,
        learning_rate: float = 0.025,
        down_sampling: float = 0.0001,
        min_count: int = 5,
        workers: int = 4,
        seed: int = 42,
        show_progress: bool = False,
        progress_every: int = 25,
    ) -> None:
        self.wl_iterations = wl_iterations
        self.dimensions = dimensions
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.down_sampling = down_sampling
        self.min_count = min_count
        self.workers = workers
        self.seed = seed
        self.show_progress = show_progress
        self.progress_every = max(int(progress_every), 1)

    def _document_from_graph(self, graph: CSRGraph) -> List[str]:
        return DeterministicWLHashing(
            graph=graph,
            wl_iterations=self.wl_iterations,
        ).get_graph_features()

    def fit(self, graphs) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)

        documents: List[TaggedDocument] = []
        t0 = time.time()
        for i, graph in enumerate(graphs):
            g = to_csr_graph(graph) if not isinstance(graph, CSRGraph) else graph
            words = self._document_from_graph(g)
            documents.append(TaggedDocument(words=words, tags=[str(i)]))
            if self.show_progress and (i + 1) % self.progress_every == 0:
                print(f"  [WL] {i + 1}/{len(graphs)} graphs  ({time.time() - t0:.1f}s)")
        if self.show_progress:
            print(f"  [WL] {len(graphs)}/{len(graphs)} done  ({time.time() - t0:.1f}s)")

        self.model = Doc2Vec(
            vector_size=self.dimensions,
            window=0,
            min_count=self.min_count,
            dm=0,
            sample=self.down_sampling,
            workers=self.workers,
            epochs=self.epochs,
            alpha=self.learning_rate,
            seed=self.seed,
        )
        self.model.build_vocab(documents)
        self.model.train(
            documents,
            total_examples=self.model.corpus_count,
            epochs=self.model.epochs,
        )

        self._embedding = np.array([
            self.model.dv[str(i)] for i in range(len(graphs))
        ])

    def get_embedding(self) -> np.ndarray:
        return self._embedding

    def infer(self, graphs: Iterable) -> np.ndarray:
        random.seed(self.seed)
        np.random.seed(self.seed)
        vectors = []
        for graph in graphs:
            g = to_csr_graph(graph) if not isinstance(graph, CSRGraph) else graph
            doc = self._document_from_graph(g)
            vectors.append(
                self.model.infer_vector(
                    doc,
                    alpha=self.learning_rate,
                    min_alpha=0.00001,
                    epochs=self.epochs,
                )
            )
        return np.array(vectors)
