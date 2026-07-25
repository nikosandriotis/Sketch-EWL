from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sketch_ewl import CSRGraph, from_edge_index


LARGE_DATASET_WARNING_BYTES = 10 * 1024 * 1024 * 1024


@dataclass(frozen=True)
class CSRCacheFiles:
    prefix: Path
    indptr: Path
    indices: Path
    prob: Path
    meta: Path


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def cache_prefix_for_record(cache_dir: Path, relative_txt_path: str) -> Path:
    return cache_dir / Path(relative_txt_path).with_suffix("")


def cache_files_for_prefix(cache_prefix: Path) -> CSRCacheFiles:
    prefix = Path(cache_prefix)
    return CSRCacheFiles(
        prefix=prefix,
        indptr=prefix.with_name(prefix.name + ".indptr.npy"),
        indices=prefix.with_name(prefix.name + ".indices.npy"),
        prob=prefix.with_name(prefix.name + ".prob.npy"),
        meta=prefix.with_name(prefix.name + ".meta.json"),
    )


def cache_exists(cache_prefix: Path) -> bool:
    files = cache_files_for_prefix(cache_prefix)
    return (
        files.indptr.exists()
        and files.indices.exists()
        and files.prob.exists()
        and files.meta.exists()
    )


def _iter_probabilistic_edgelist(
    path: Path,
) -> Iterator[Tuple[int, int, int, float]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 3:
                raise ValueError(
                    f"Expected three columns at line {line_number} in {path}."
                )

            yield line_number, int(parts[0]), int(parts[1]), float(parts[2])


def read_probabilistic_edgelist_arrays(
    path: Path,
    *,
    n_nodes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_count = 0
    for _, src_node, dst_node, _ in _iter_probabilistic_edgelist(path):
        if src_node < 0 or src_node >= n_nodes or dst_node < 0 or dst_node >= n_nodes:
            raise ValueError(
                f"Edge endpoint outside [0, {n_nodes}) in {path}: ({src_node}, {dst_node})."
            )
        row_count += 1

    src = np.empty(row_count, dtype=np.int64)
    dst = np.empty(row_count, dtype=np.int64)
    prob = np.empty(row_count, dtype=np.float32)

    cursor = 0
    for _, src_node, dst_node, probability in _iter_probabilistic_edgelist(path):
        src[cursor] = src_node
        dst[cursor] = dst_node
        prob[cursor] = np.float32(probability)
        cursor += 1

    return src, dst, prob


def build_csr_graph_from_txt_generic(path: Path, *, n_nodes: int) -> CSRGraph:
    src, dst, prob = read_probabilistic_edgelist_arrays(path, n_nodes=n_nodes)
    return from_edge_index(
        n_nodes=n_nodes,
        src=src,
        dst=dst,
        edge_attributes={"prob": prob},
    )


def build_csr_graph_from_txt_direct(path: Path, *, n_nodes: int) -> CSRGraph:
    """
    Build normalized symmetric CSR directly from `src dst prob` text.

    This path assumes the dataset stores each undirected edge once and does not
    rely on materializing full `src`, `dst`, `prob` arrays before CSR creation.
    Missing self-loops are added with `NaN` probabilities to match the generic
    CSR path semantics.
    """

    degree_counts = np.zeros(n_nodes, dtype=np.int64)
    has_self_loop = np.zeros(n_nodes, dtype=bool)

    for _, src_node, dst_node, _ in _iter_probabilistic_edgelist(path):
        if src_node < 0 or src_node >= n_nodes or dst_node < 0 or dst_node >= n_nodes:
            raise ValueError(
                f"Edge endpoint outside [0, {n_nodes}) in {path}: ({src_node}, {dst_node})."
            )

        if src_node == dst_node:
            degree_counts[src_node] += 1
            has_self_loop[src_node] = True
        else:
            degree_counts[src_node] += 1
            degree_counts[dst_node] += 1

    missing_self_loops = np.flatnonzero(~has_self_loop).astype(np.int64, copy=False)
    if missing_self_loops.size:
        degree_counts[missing_self_loops] += 1

    indptr = np.empty(n_nodes + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(degree_counts, out=indptr[1:])

    indices = np.empty(int(indptr[-1]), dtype=np.int32)
    prob = np.empty(int(indptr[-1]), dtype=np.float32)
    cursor = indptr[:-1].copy()

    for _, src_node, dst_node, probability in _iter_probabilistic_edgelist(path):
        probability32 = np.float32(probability)
        if src_node == dst_node:
            position = int(cursor[src_node])
            indices[position] = src_node
            prob[position] = probability32
            cursor[src_node] += 1
        else:
            position = int(cursor[src_node])
            indices[position] = dst_node
            prob[position] = probability32
            cursor[src_node] += 1

            position = int(cursor[dst_node])
            indices[position] = src_node
            prob[position] = probability32
            cursor[dst_node] += 1

    for node in missing_self_loops:
        position = int(cursor[node])
        indices[position] = int(node)
        prob[position] = np.float32(np.nan)
        cursor[node] += 1

    if not np.array_equal(cursor, indptr[1:]):
        raise RuntimeError(f"CSR fill mismatch while building {path}.")

    return CSRGraph(
        n_nodes=n_nodes,
        indptr=indptr,
        indices=indices,
        edge_attributes={"prob": prob},
    )


def load_csr_graph_from_txt(
    path: Path,
    *,
    n_nodes: int,
    builder: str = "direct",
) -> CSRGraph:
    if builder == "direct":
        return build_csr_graph_from_txt_direct(path, n_nodes=n_nodes)
    if builder == "generic":
        return build_csr_graph_from_txt_generic(path, n_nodes=n_nodes)
    raise ValueError(f"Unsupported txt CSR builder: {builder}")


def save_csr_graph_cache(
    graph: CSRGraph,
    cache_prefix: Path,
    *,
    source_txt_path: Optional[Path] = None,
) -> None:
    files = cache_files_for_prefix(cache_prefix)
    files.prefix.parent.mkdir(parents=True, exist_ok=True)

    indptr = np.asarray(graph.indptr, dtype=np.int64)
    indices = np.asarray(graph.indices, dtype=np.int32)

    edge_attributes = graph.edge_attributes or {}
    if "prob" not in edge_attributes:
        raise ValueError("Expected probabilistic CSR graphs to contain a `prob` edge attribute.")
    prob = np.asarray(edge_attributes["prob"], dtype=np.float32)

    np.save(files.indptr, indptr, allow_pickle=False)
    np.save(files.indices, indices, allow_pickle=False)
    np.save(files.prob, prob, allow_pickle=False)

    metadata = {
        "n_nodes": int(graph.n_nodes),
        "adjacency_entries": int(indices.shape[0]),
        "has_probability": True,
        "indptr_dtype": str(indptr.dtype),
        "indices_dtype": str(indices.dtype),
        "prob_dtype": str(prob.dtype),
        "source_txt_path": None if source_txt_path is None else str(source_txt_path),
    }
    with files.meta.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle)


def load_csr_graph_cache(cache_prefix: Path, *, mmap_mode: str = "r") -> CSRGraph:
    files = cache_files_for_prefix(cache_prefix)
    with files.meta.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    edge_attributes = None
    if metadata.get("has_probability", True):
        edge_attributes = {
            "prob": np.load(files.prob, allow_pickle=False, mmap_mode=mmap_mode)
        }

    return CSRGraph(
        n_nodes=int(metadata["n_nodes"]),
        indptr=np.load(files.indptr, allow_pickle=False, mmap_mode=mmap_mode),
        indices=np.load(files.indices, allow_pickle=False, mmap_mode=mmap_mode),
        edge_attributes=edge_attributes,
    )


def load_or_build_csr_graph(
    *,
    txt_path: Path,
    n_nodes: int,
    graph_format: str,
    cache_prefix: Optional[Path],
    build_cache_if_missing: bool,
    txt_builder: str,
    mmap_mode: str,
) -> CSRGraph:
    if graph_format == "txt":
        return load_csr_graph_from_txt(txt_path, n_nodes=n_nodes, builder=txt_builder)

    if graph_format != "csr_memmap":
        raise ValueError(f"Unsupported graph format: {graph_format}")

    if cache_prefix is None:
        raise ValueError("`cache_prefix` is required for `graph_format=csr_memmap`.")

    if cache_exists(cache_prefix):
        return load_csr_graph_cache(cache_prefix, mmap_mode=mmap_mode)

    if not build_cache_if_missing:
        raise FileNotFoundError(
            f"CSR memmap cache files not found for {txt_path}. Expected prefix: {cache_prefix}. "
            "Prebuild the cache with build_uncertain_graphs_csr_cache.py, or use "
            "--build-cache-if-missing as a fallback."
        )

    graph = load_csr_graph_from_txt(txt_path, n_nodes=n_nodes, builder=txt_builder)
    save_csr_graph_cache(graph, cache_prefix, source_txt_path=txt_path)
    return graph


def load_dataset_index(
    dataset_dir: Path,
    *,
    graph_format: str,
    cache_dir: Optional[Path],
) -> Tuple[List[Dict[str, object]], np.ndarray, np.ndarray, List[Dict[str, object]], Dict[str, object]]:
    labels_file = dataset_dir / "labels.csv"
    records: List[Dict[str, object]] = []
    labels: List[int] = []
    groups: List[str] = []
    graph_info: List[Dict[str, object]] = []

    stats: Dict[str, object] = {
        "total_rows_in_labels_csv": 0,
        "missing_source_files_skipped": 0,
        "available_graphs": 0,
        "groups_before_loading": set(),
        "groups_after_loading": set(),
        "class_counts_after_loading": {},
        "original_domain_counts_after_loading": {},
        "total_source_bytes": 0,
        "max_n_nodes": 0,
        "max_n_edges": 0,
    }
    class_counts: Dict[int, int] = {}
    domain_counts: Dict[str, int] = {}

    with labels_file.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            stats["total_rows_in_labels_csv"] += 1
            stats["groups_before_loading"].add(row["group_id"])

            txt_path = dataset_dir / row["file_path"]
            if not txt_path.exists():
                stats["missing_source_files_skipped"] += 1
                continue

            source_bytes = int(txt_path.stat().st_size)
            n_nodes = int(row["n_nodes"])
            n_edges = int(row["n_edges"])

            cache_prefix = None
            if cache_dir is not None:
                cache_prefix = cache_prefix_for_record(cache_dir, row["file_path"])

            record = {
                "graph_id": row["graph_id"],
                "base_graph": row["base_graph"],
                "group_id": row["group_id"],
                "class_id": int(row["class_id"]),
                "class_name": row["class_name"],
                "original_domain": row.get("original_domain", "unknown"),
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "txt_path": txt_path,
                "cache_prefix": cache_prefix,
                "graph_format": graph_format,
                "source_bytes": source_bytes,
            }
            records.append(record)
            labels.append(int(row["class_id"]))
            groups.append(row["group_id"])
            graph_info.append(
                {
                    "graph_id": row["graph_id"],
                    "base_graph": row["base_graph"],
                    "original_domain": row.get("original_domain", "unknown"),
                    "class_id": int(row["class_id"]),
                    "class_name": row["class_name"],
                    "n_nodes": n_nodes,
                    "n_edges": n_edges,
                    "source_bytes": source_bytes,
                }
            )

            stats["available_graphs"] += 1
            stats["groups_after_loading"].add(row["group_id"])
            stats["total_source_bytes"] += source_bytes
            stats["max_n_nodes"] = max(int(stats["max_n_nodes"]), n_nodes)
            stats["max_n_edges"] = max(int(stats["max_n_edges"]), n_edges)
            class_counts[int(row["class_id"])] = class_counts.get(int(row["class_id"]), 0) + 1
            domain = row.get("original_domain", "unknown")
            domain_counts[domain] = domain_counts.get(domain, 0) + 1

    stats["groups_before_loading"] = len(stats["groups_before_loading"])
    stats["groups_after_loading"] = len(stats["groups_after_loading"])
    stats["class_counts_after_loading"] = class_counts
    stats["original_domain_counts_after_loading"] = domain_counts
    stats["total_source_bytes_human"] = format_bytes(int(stats["total_source_bytes"]))
    stats["huge_dataset_warning_threshold_bytes"] = LARGE_DATASET_WARNING_BYTES

    return records, np.asarray(labels), np.asarray(groups), graph_info, stats


def iter_graph_records(
    records: Sequence[Dict[str, object]],
    indices: Iterable[int],
    *,
    build_cache_if_missing: bool,
    txt_builder: str = "direct",
    mmap_mode: str = None,
) -> Iterator[CSRGraph]:
    for index in indices:
        record = records[int(index)]
        yield load_or_build_csr_graph(
            txt_path=record["txt_path"],
            n_nodes=int(record["n_nodes"]),
            graph_format=str(record["graph_format"]),
            cache_prefix=record["cache_prefix"],
            build_cache_if_missing=build_cache_if_missing,
            txt_builder=txt_builder,
            mmap_mode=mmap_mode,
        )


class CSRRecordGraphSource:
    def __init__(
        self,
        records: Sequence[Dict[str, object]],
        indices: Iterable[int],
        *,
        build_cache_if_missing: bool,
        txt_builder: str = "direct",
        mmap_mode: str = None,
    ) -> None:
        self.records = records
        self.indices = tuple(int(index) for index in indices)
        self.build_cache_if_missing = bool(build_cache_if_missing)
        self.txt_builder = txt_builder
        self.mmap_mode = mmap_mode

    def __iter__(self) -> Iterator[CSRGraph]:
        return iter_graph_records(
            self.records,
            self.indices,
            build_cache_if_missing=self.build_cache_if_missing,
            txt_builder=self.txt_builder,
            mmap_mode=self.mmap_mode,
        )

    def __len__(self) -> int:
        return len(self.indices)


def load_graph_batch(
    records: Sequence[Dict[str, object]],
    indices: Iterable[int],
    *,
    build_cache_if_missing: bool,
    txt_builder: str = "direct",
    mmap_mode: str = None,
) -> List[CSRGraph]:
    return list(
        iter_graph_records(
            records,
            indices,
            build_cache_if_missing=build_cache_if_missing,
            txt_builder=txt_builder,
            mmap_mode=mmap_mode,
        )
    )
