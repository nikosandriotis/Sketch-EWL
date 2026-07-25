#!/usr/bin/env python3
"""
Load 27_SCHZ_CTRL_dataset.mat (MATLAB v7.3 / HDF5) into Python.

Expected structure:
SC_FC_Connectomes/
    FC_correlation/
        ctrl -> references to 5 arrays
        schz -> references to 5 arrays
    SC_ADC/
    SC_density/
    SC_gFA/
    SC_length_of_fibers/
    SC_number_of_fibers/
    demographics

Each modality/group contains 5 arrays with shapes:
(27, 83, 83), (27, 129, 129), (27, 234, 234), (27, 463, 463), (27, 1015, 1015)
"""

from __future__ import annotations

import h5py
import numpy as np
from pathlib import Path
from typing import Any

PARCELLATIONS = [83, 129, 234, 463, 1015]
MODALITIES = [
    "FC_correlation",
    "SC_ADC",
    "SC_density",
    "SC_gFA",
    "SC_length_of_fibers",
    "SC_number_of_fibers",
]
GROUPS = ["ctrl", "schz"]


def _dereference_cell_array_column(h5file: h5py.File, dataset: h5py.Dataset) -> list[np.ndarray]:
    """
    MATLAB cell arrays in v7.3 files are often stored as HDF5 datasets of object references.
    For this file, each group dataset has shape (5, 1), where each entry points to one 3D array.
    """
    if dataset.dtype.kind != "O":
        raise TypeError(
            f"Expected object-reference dataset, got dtype={dataset.dtype} at {dataset.name}"
        )

    arrays = []
    flat_refs = dataset[:, 0] if dataset.ndim == 2 and dataset.shape[1] == 1 else dataset[()]
    flat_refs = np.ravel(flat_refs)

    for ref in flat_refs:
        arr = np.array(h5file[ref])
        arrays.append(arr)

    return arrays


def load_connectomes(mat_path: str | Path) -> dict[str, Any]:
    """
    Load the MATLAB file into a nested Python dict.

    Returns:
        data[modality][group][parcellation] -> np.ndarray of shape (27, N, N)
    """
    mat_path = Path(mat_path)

    if not mat_path.exists():
        raise FileNotFoundError(f"File not found: {mat_path}")

    result: dict[str, Any] = {
        "source_file": str(mat_path),
        "parcellations": PARCELLATIONS,
        "modalities": {},
    }

    with h5py.File(mat_path, "r") as f:
        root = f["SC_FC_Connectomes"]

        for modality in MODALITIES:
            modality_group = root[modality]
            result["modalities"][modality] = {}

            for group in GROUPS:
                ref_dataset = modality_group[group]
                arrays = _dereference_cell_array_column(f, ref_dataset)

                if len(arrays) != len(PARCELLATIONS):
                    raise ValueError(
                        f"{modality}/{group}: expected {len(PARCELLATIONS)} arrays, got {len(arrays)}"
                    )

                result["modalities"][modality][group] = {
                    n_regions: arr
                    for n_regions, arr in zip(PARCELLATIONS, arrays)
                }

    return result


def print_summary(data: dict[str, Any]) -> None:
    print(f"Loaded: {data['source_file']}")
    print()

    for modality, groups in data["modalities"].items():
        print(f"{modality}")
        for group, matrices_by_size in groups.items():
            shapes = {
                size: matrices_by_size[size].shape
                for size in sorted(matrices_by_size.keys())
            }
            print(f"  {group}: {shapes}")
        print()


def example_usage(data: dict[str, Any]) -> None:
    """
    A few examples of how to access the matrices.
    """
    # Example: functional connectivity, controls, 83-region atlas
    fc_ctrl_83 = data["modalities"]["FC_correlation"]["ctrl"][83]
    print("FC ctrl 83 shape:", fc_ctrl_83.shape)  # (27, 83, 83)

    # Example: first control subject's 83x83 FC matrix
    subj0_fc = fc_ctrl_83[0]
    print("First control subject FC(83) matrix shape:", subj0_fc.shape)

    # Example: schizophrenia structural number-of-fibers at 234 regions
    sc_schz_234 = data["modalities"]["SC_number_of_fibers"]["schz"][234]
    print("SC number_of_fibers schz 234 shape:", sc_schz_234.shape)

    # Example: check symmetry for one matrix
    is_symmetric = np.allclose(subj0_fc, subj0_fc.T, atol=1e-8)
    print("First FC matrix symmetric:", is_symmetric)


def save_as_npz(data: dict[str, Any], out_path: str | Path) -> None:
    """
    Save all arrays into a compressed .npz file with flat keys.
    """
    out = {}
    for modality, groups in data["modalities"].items():
        for group, matrices_by_size in groups.items():
            for size, arr in matrices_by_size.items():
                key = f"{modality}__{group}__{size}"
                out[key] = arr

    out_path = Path(out_path)
    np.savez_compressed(out_path, **out)
    print(f"Saved compressed arrays to: {out_path}")


if __name__ == "__main__":
    mat_file = "../27_SCHZ_CTRL_dataset.mat"   # change this if needed
    data = load_connectomes(mat_file)
    print_summary(data)
    example_usage(data)

    # Optional:
    # save_as_npz(data, "27_SCHZ_CTRL_dataset.npz")