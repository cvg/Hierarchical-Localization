from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, overload

import cv2
import h5py
import numpy as np
import pycolmap

from .parsers import names_to_pair, names_to_pair_old
from .typing import NDArrayN, NDArrayNx2, NDArrayNx2Int


def read_image(path: Path | str, grayscale: bool = False) -> np.ndarray:
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot read image {path}.")
    if not grayscale and len(image.shape) == 3:
        image = image[:, :, ::-1]  # BGR to RGB
    return image


def list_h5_names(path: Path | str) -> list[str]:
    names: list[str] = []
    with h5py.File(str(path), "r", libver="latest") as fd:

        def visit_fn(_: str, obj: h5py.HLObject) -> None:
            if isinstance(obj, h5py.Dataset):
                names.append(obj.parent.name.strip("/"))

        fd.visititems(visit_fn)
    return list(set(names))


@overload
def get_keypoints(
    path: Path | str, name: str, return_uncertainty: Literal[False] = False
) -> NDArrayNx2: ...


@overload
def get_keypoints(
    path: Path | str, name: str, return_uncertainty: Literal[True]
) -> tuple[NDArrayNx2, float | np.floating[Any] | None]: ...


@overload
def get_keypoints(
    path: Path | str, name: str, return_uncertainty: bool
) -> NDArrayNx2 | tuple[NDArrayNx2, float | np.floating[Any] | None]: ...


def get_keypoints(
    path: Path | str, name: str, return_uncertainty: bool = False
) -> NDArrayNx2 | tuple[NDArrayNx2, float | np.floating[Any] | None]:
    with h5py.File(str(path), "r", libver="latest") as hfile:
        dset = hfile[name]["keypoints"]
        p = dset.__array__()
        uncertainty = dset.attrs.get("uncertainty")
    if return_uncertainty:
        return p, uncertainty
    return p


def find_pair(hfile: h5py.File, name0: str, name1: str) -> tuple[str, bool]:
    pair = names_to_pair(name0, name1)
    if pair in hfile:
        return pair, False
    pair = names_to_pair(name1, name0)
    if pair in hfile:
        return pair, True
    # older, less efficient format
    pair = names_to_pair_old(name0, name1)
    if pair in hfile:
        return pair, False
    pair = names_to_pair_old(name1, name0)
    if pair in hfile:
        return pair, True
    raise ValueError(
        f"Could not find pair {(name0, name1)}... "
        "Maybe you matched with a different list of pairs? "
    )


def get_matches(
    path: Path | str, name0: str, name1: str
) -> tuple[NDArrayNx2Int, NDArrayN]:
    with h5py.File(str(path), "r", libver="latest") as hfile:
        pair, reverse = find_pair(hfile, name0, name1)
        matches = hfile[pair]["matches0"].__array__()
        scores = hfile[pair]["matching_scores0"].__array__()
    idx = np.where(matches != -1)[0]
    matches = np.stack([idx, matches[idx]], -1)
    if reverse:
        matches = np.flip(matches, -1)
    scores = scores[idx]
    return matches, scores


def write_poses(
    poses: Mapping[str, pycolmap.Rigid3d],
    path: Path | str,
    prepend_camera_name: bool,
) -> None:
    with open(path, "w") as f:
        for query, t in poses.items():
            qvec = " ".join(map(str, t.rotation.quat[[3, 0, 1, 2]]))
            tvec = " ".join(map(str, t.translation))
            name = query.split("/")[-1]
            if prepend_camera_name:
                name = query.split("/")[-2] + "/" + name
            f.write(f"{name} {qvec} {tvec}\n")
