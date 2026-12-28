from typing import Any, Literal, TypeAlias

import numpy as np

NDArray3: TypeAlias = np.ndarray[tuple[Literal[3]], np.dtype[np.float64]]
NDArray3x3: TypeAlias = np.ndarray[tuple[Literal[3], Literal[3]], np.dtype[np.float64]]
NDArray4: TypeAlias = np.ndarray[tuple[Literal[4]], np.dtype[np.float64]]
NDArray4x4: TypeAlias = np.ndarray[tuple[Literal[4], Literal[4]], np.dtype[np.float64]]

NDArrayN: TypeAlias = np.ndarray[tuple[int], np.dtype[np.floating[Any]]]
NDArrayNInt: TypeAlias = np.ndarray[tuple[int], np.dtype[np.integer[Any]]]
NDArrayNBool: TypeAlias = np.ndarray[tuple[int], np.dtype[np.bool_]]
NDArrayNx2: TypeAlias = np.ndarray[tuple[int, Literal[2]], np.dtype[np.floating[Any]]]
NDArrayNx3: TypeAlias = np.ndarray[tuple[int, Literal[3]], np.dtype[np.floating[Any]]]
NDArrayNx2Int: TypeAlias = np.ndarray[tuple[int, Literal[2]], np.dtype[np.integer[Any]]]
NDArrayNxN: TypeAlias = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]
NDArrayMxN: TypeAlias = np.ndarray[tuple[int, int], np.dtype[np.floating[Any]]]
NDArrayMxNBool: TypeAlias = np.ndarray[tuple[int, int], np.dtype[np.bool_]]
