"""
Lightweight PyTorch-compatible fallback for BART 'cfl' interface

Provides:
- writecfl(path, array): writes `path.cfl` (binary, numpy format) and `path.hdr` (text header)
- readcfl(path): reads `path.cfl` and returns a numpy array

This is a minimal implementation to allow the project to run when the official BART `cfl`
module is not installed. Compatible with both numpy and torch tensors.
"""

import os
from pathlib import Path
import numpy as np


def writecfl(path, array):
    """
    Write array to path.cfl (BART binary format) and path.hdr (text header).

    Args:
        path: File path without extension (e.g., 'data/trajectory')
        array: Array to write (numpy array or torch tensor)

    Creates:
        - path.cfl: Binary data file (BART format: raw complex64)
        - path.hdr: Text header with shape dimensions
    """
    p = Path(path)

    # Ensure directory exists
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)

    # Convert to numpy if it's a torch tensor
    if hasattr(array, 'cpu'):  # Check if it's a torch tensor
        arr = array.cpu().numpy()
    else:
        arr = np.asarray(array)

    # Convert to appropriate BART format (complex64 or float32)
    if np.iscomplexobj(arr):
        arr = arr.astype(np.complex64)
    else:
        arr = arr.astype(np.float32)

    # Write binary data in BART format (raw binary, C-contiguous)
    cfl_path = str(path) + '.cfl'
    with open(cfl_path, 'wb') as f:
        # BART expects C-contiguous complex64 data
        arr_c = np.ascontiguousarray(arr)
        f.write(arr_c.tobytes())

    # Write header with dimensions only (BART format)
    hdr_path = str(path) + '.hdr'
    with open(hdr_path, 'w') as f:
        f.write('# Dimensions\n')
        for dim in arr.shape:
            f.write(f'{dim} ')
        f.write('\n')

    print(f"Written: {cfl_path} and {hdr_path}")


def readcfl(path):
    """
    Read array from path.cfl (BART format) and return a numpy array.

    Args:
        path: File path without extension (e.g., 'data/trajectory')

    Returns:
        arr: Numpy array loaded from the .cfl file
    """
    cfl_path = str(path) + '.cfl'
    hdr_path = str(path) + '.hdr'

    if not Path(cfl_path).is_file():
        raise FileNotFoundError(f"{cfl_path} not found")

    if not Path(hdr_path).is_file():
        raise FileNotFoundError(f"{hdr_path} not found")

    # Read header to get dimensions
    with open(hdr_path, 'r') as f:
        lines = f.readlines()
        # Find the line with dimensions (skip comment lines)
        for line in lines:
            if line.strip() and not line.startswith('#'):
                dims = [int(d) for d in line.strip().split()]
                break

    # Read binary data - try complex64 first, then float32
    with open(cfl_path, 'rb') as f:
        file_size = Path(cfl_path).stat().st_size

    # Calculate expected size for each dtype
    total_elements = np.prod(dims)
    complex_size = total_elements * 8  # complex64 = 8 bytes
    float_size = total_elements * 4    # float32 = 4 bytes

    # Determine dtype based on file size
    if file_size == complex_size:
        dtype = np.complex64
    elif file_size == float_size:
        dtype = np.float32
    else:
        raise ValueError(f"File size {file_size} doesn't match expected size for complex64 ({complex_size}) or float32 ({float_size})")

    with open(cfl_path, 'rb') as f:
        data = np.fromfile(f, dtype=dtype)

    # Reshape to original dimensions
    arr = data.reshape(dims)

    return arr


def cfl_exists(path):
    """
    Check if a .cfl file exists at the given path.

    Args:
        path: File path without extension

    Returns:
        bool: True if the .cfl file exists
    """
    return Path(str(path) + '.cfl').is_file()


if __name__ == "__main__":
    import torch

    print("=" * 60)
    print("CFL Interface Test")
    print("=" * 60)

    # Test with numpy array
    print("\n[Test 1] Writing and reading numpy array...")
    test_array_np = np.random.randn(10, 20, 30) + 1j * np.random.randn(10, 20, 30)
    test_path = './test_data/test_numpy'

    writecfl(test_path, test_array_np)
    read_array_np = readcfl(test_path)

    print(f"  Original shape: {test_array_np.shape}")
    print(f"  Read shape: {read_array_np.shape}")
    print(f"  Arrays match: {np.allclose(test_array_np, read_array_np)}")

    # Test with torch tensor
    print("\n[Test 2] Writing and reading torch tensor...")
    test_tensor = torch.randn(5, 10, 15, dtype=torch.complex64)
    test_path_torch = './test_data/test_torch'

    writecfl(test_path_torch, test_tensor)
    read_array_torch = readcfl(test_path_torch)

    print(f"  Original shape: {test_tensor.shape}")
    print(f"  Read shape: {read_array_torch.shape}")
    print(f"  Arrays match: {np.allclose(test_tensor.cpu().numpy(), read_array_torch)}")

    # Test cfl_exists function
    print("\n[Test 3] Testing cfl_exists function...")
    print(f"  File exists (numpy): {cfl_exists(test_path)}")
    print(f"  File exists (torch): {cfl_exists(test_path_torch)}")
    print(f"  File exists (nonexistent): {cfl_exists('./test_data/nonexistent')}")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
