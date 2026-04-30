"""File I/O utilities for prefix structures."""
from __future__ import annotations


import numpy as np
from pathlib import Path

from src.utils.validation import check_legal


def save_mat_as_str(mat: np.ndarray, path: str) -> None:
    """Save a matrix as a string file with space-separated integers.
    
    Args:
        mat: Numpy array to save
        path: Output file path
    """
    mat_ls = mat.astype(np.long).tolist()

    with open(path, 'w') as f:
        for row in mat_ls:
            r = " ".join(map(lambda i: str(i), row))
            f.write(r + "\n")


def load_mat_from_str(path: str| Path) -> np.ndarray:
    """Load a matrix from a string file with space-separated integers.
    
    Args:
        path: Input file path
        
    Returns:
        Loaded matrix as numpy array
        
    Raises:
        AssertionError: If loaded matrix is not legal
    """
    matrix = []
    with open(path, 'r') as f:
        for line in f:
            # Remove any extra whitespace and split the line into elements
            row = [int(num) for num in line.strip().split()]
            matrix.append(row)

    matrix = np.array(matrix, dtype=np.long)
    assert check_legal(matrix), "Loaded matrix is not a legal prefix structure"

    return matrix


__all__ = ["save_mat_as_str", "load_mat_from_str"]
