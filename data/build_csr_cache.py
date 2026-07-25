#!/usr/bin/env python3
from __future__ import annotations

import csv
import gc
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from csr_io import (
    cache_exists,
    cache_prefix_for_record,
    format_bytes,
    load_csr_graph_from_txt,
    save_csr_graph_cache,
)


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Offline builder for per-graph memory-mappable CSR caches. "
            "Recommended for very large uncertain_graphs_dataset runs."
        ),
    )
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--txt-builder",
        choices=["direct", "generic"],
        default="direct",
        help="Text-to-CSR builder. Use `direct` for the low-RAM two-pass path.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help=(
            "Number of parallel worker processes for offline cache building. "
            "Keep this low for huge graphs because peak RAM scales with concurrent workers."
        ),
    )
    return parser.parse_args()


def _pool_context() -> mp.context.BaseContext:
    try:
        return mp.get_context("fork")
    except ValueError:
        return mp.get_context()


def _build_one_cache(task: Tuple[str, str, int, str]) -> str:
    txt_path_str, cache_prefix_str, n_nodes, txt_builder = task
    txt_path = Path(txt_path_str)
    cache_prefix = Path(cache_prefix_str)

    graph = load_csr_graph_from_txt(
        txt_path,
        n_nodes=int(n_nodes),
        builder=txt_builder,
    )
    save_csr_graph_cache(graph, cache_prefix, source_txt_path=txt_path)
    return txt_path_str


def _print_progress(
    *,
    total: int,
    written: int,
    skipped: int,
    total_source_bytes: int,
    start_time: float,
) -> None:
    elapsed = time.time() - start_time
    finished = written + skipped
    print(
        f"Processed {finished}/{total} graphs | written={written} skipped={skipped} "
        f"source_read={format_bytes(total_source_bytes)} elapsed={elapsed:.1f}s"
    )


def _collect_tasks(
    *,
    dataset_dir: Path,
    cache_dir: Path,
    labels_file: Path,
    skip_existing: bool,
    txt_builder: str,
) -> Tuple[int, int, int, int, List[Tuple[str, str, int, str]]]:
    total = 0
    written = 0
    skipped = 0
    total_source_bytes = 0
    tasks: List[Tuple[str, str, int, str]] = []

    with labels_file.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total += 1
            txt_path = dataset_dir / row["file_path"]
            cache_prefix = cache_prefix_for_record(cache_dir, row["file_path"])

            if not txt_path.exists():
                print(f"Missing source file, skipping: {txt_path}")
                continue

            total_source_bytes += int(txt_path.stat().st_size)

            if skip_existing and cache_exists(cache_prefix):
                skipped += 1
                continue

            tasks.append(
                (
                    str(txt_path),
                    str(cache_prefix),
                    int(row["n_nodes"]),
                    txt_builder,
                )
            )

    return total, written, skipped, total_source_bytes, tasks


def _run_sequential(
    tasks: Iterable[Tuple[str, str, int, str]],
    *,
    total: int,
    written: int,
    skipped: int,
    total_source_bytes: int,
    start_time: float,
) -> int:
    for task_index, task in enumerate(tasks, start=1):
        _build_one_cache(task)
        written += 1
        gc.collect()
        if (written + skipped) % 10 == 0:
            _print_progress(
                total=total,
                written=written,
                skipped=skipped,
                total_source_bytes=total_source_bytes,
                start_time=start_time,
            )
    return written


def _run_parallel(
    tasks: List[Tuple[str, str, int, str]],
    *,
    jobs: int,
    total: int,
    written: int,
    skipped: int,
    total_source_bytes: int,
    start_time: float,
) -> int:
    context = _pool_context()
    with context.Pool(processes=jobs, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(_build_one_cache, tasks, chunksize=1):
            written += 1
            if (written + skipped) % 10 == 0:
                _print_progress(
                    total=total,
                    written=written,
                    skipped=skipped,
                    total_source_bytes=total_source_bytes,
                    start_time=start_time,
                )
    return written


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset).resolve()
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else dataset_dir / "_csr_memmap_cache"
    labels_file = dataset_dir / "labels.csv"
    jobs = max(int(args.jobs), 1)

    print(f"Dataset: {dataset_dir}")
    print(f"Cache dir: {cache_dir}")
    print(f"Skip existing: {args.skip_existing}")
    print(f"TXT builder: {args.txt_builder}")
    print(f"Jobs: {jobs}")

    cache_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    total, written, skipped, total_source_bytes, tasks = _collect_tasks(
        dataset_dir=dataset_dir,
        cache_dir=cache_dir,
        labels_file=labels_file,
        skip_existing=args.skip_existing,
        txt_builder=args.txt_builder,
    )

    if jobs == 1 or not tasks:
        written = _run_sequential(
            tasks,
            total=total,
            written=written,
            skipped=skipped,
            total_source_bytes=total_source_bytes,
            start_time=start_time,
        )
    else:
        written = _run_parallel(
            tasks,
            jobs=jobs,
            total=total,
            written=written,
            skipped=skipped,
            total_source_bytes=total_source_bytes,
            start_time=start_time,
        )

    elapsed = time.time() - start_time
    print("Done")
    print(f"  Total rows: {total}")
    print(f"  Written: {written}")
    print(f"  Skipped: {skipped}")
    print(f"  Source bytes seen: {format_bytes(total_source_bytes)}")
    print(f"  Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
