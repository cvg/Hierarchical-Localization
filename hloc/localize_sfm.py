import argparse
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pycolmap
from tqdm import tqdm

from . import logger
from .utils.io import get_keypoints, get_matches, write_poses
from .utils.parsers import parse_image_lists, parse_retrieval
from .utils.typing import NDArrayNInt, NDArrayNx2


def do_covisibility_clustering(
    frame_ids: list[int], reconstruction: pycolmap.Reconstruction
) -> list[list[int]]:
    clusters: list[list[int]] = []
    visited: set[int] = set()
    frame_ids_set = set(frame_ids)
    for frame_id in frame_ids:
        # Check if already labeled
        if frame_id in visited:
            continue

        # New component
        clusters.append([])
        queue = {frame_id}
        while queue:
            exploration_frame = queue.pop()

            # Already part of the component
            if exploration_frame in visited:
                continue
            visited.add(exploration_frame)
            clusters[-1].append(exploration_frame)

            observed = reconstruction.images[
                exploration_frame
            ].get_observation_points2D()
            connected_frames = {
                obs.image_id
                for p2D in observed
                for obs in reconstruction.points3D[p2D.point3D_id].track.elements
            }
            connected_frames &= frame_ids_set
            connected_frames -= visited
            queue |= connected_frames

    clusters = sorted(clusters, key=len, reverse=True)
    return clusters


class QueryLocalizer:
    def __init__(
        self,
        reconstruction: pycolmap.Reconstruction,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.reconstruction = reconstruction
        self.config = config or {}
        unknown_keys = set(self.config) - {"estimation", "refinement"}
        if unknown_keys:
            raise ValueError(
                f"Unknown QueryLocalizer config keys: {sorted(unknown_keys)}"
            )
        est_conf = self.config.get("estimation")
        ref_conf = self.config.get("refinement")
        self.estimation_options = (
            est_conf
            if isinstance(est_conf, pycolmap.AbsolutePoseEstimationOptions)
            else pycolmap.AbsolutePoseEstimationOptions(est_conf or {})
        )
        self.refinement_options = (
            ref_conf
            if isinstance(ref_conf, pycolmap.AbsolutePoseRefinementOptions)
            else pycolmap.AbsolutePoseRefinementOptions(ref_conf or {})
        )

    def localize(
        self,
        points2D_all: NDArrayNx2,
        points2D_idxs: list[int] | NDArrayNInt,
        points3D_id: list[int] | NDArrayNInt,
        query_camera: pycolmap.Camera,
    ) -> dict[str, Any] | None:
        points2D = points2D_all[points2D_idxs]
        if points2D.shape[0] == 0:
            return None
        points3D = np.asarray(
            [self.reconstruction.points3D[j].xyz for j in points3D_id],
            dtype=np.float64,
        )
        return pycolmap.estimate_and_refine_absolute_pose(
            points2D,
            points3D,
            query_camera,
            estimation_options=self.estimation_options,
            refinement_options=self.refinement_options,
        )


def pose_from_cluster(
    localizer: QueryLocalizer,
    qname: str,
    query_camera: pycolmap.Camera,
    db_ids: list[int],
    features_path: Path,
    matches_path: Path,
    **kwargs: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    kpq = get_keypoints(features_path, qname)
    kpq += 0.5  # COLMAP coordinates

    kp_idx_to_3D: dict[int, list[int]] = defaultdict(list)
    kp_idx_to_3D_to_db: dict[int, dict[int, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    num_matches = 0
    for i, db_id in enumerate(db_ids):
        image = localizer.reconstruction.images[db_id]
        if image.num_points3D == 0:
            logger.debug(f"No 3D points found for {image.name}.")
            continue
        matches, _ = get_matches(matches_path, qname, image.name)
        for idx, m in matches:
            p2D = image.point2D(int(m))
            if not p2D.has_point3D():
                continue
            id_3D = p2D.point3D_id
            num_matches += 1
            kp_idx_to_3D_to_db[int(idx)][id_3D].append(i)
            # avoid duplicate observations
            if id_3D not in kp_idx_to_3D[int(idx)]:
                kp_idx_to_3D[int(idx)].append(id_3D)

    idxs = list(kp_idx_to_3D.keys())
    mkp_idxs = [i for i in idxs for _ in kp_idx_to_3D[i]]
    mp3d_ids = [j for i in idxs for j in kp_idx_to_3D[i]]
    ret = localizer.localize(kpq, mkp_idxs, mp3d_ids, query_camera, **kwargs)
    if ret is not None:
        ret["camera"] = query_camera

    # mostly for logging and post-processing
    mkp_to_3D_to_db = [
        (j, kp_idx_to_3D_to_db[i][j]) for i in idxs for j in kp_idx_to_3D[i]
    ]
    log: dict[str, Any] = {
        "db": db_ids,
        "PnP_ret": ret,
        "keypoints_query": kpq[mkp_idxs],
        "points3D_ids": mp3d_ids,
        "points3D_xyz": None,  # we don't log xyz anymore because of file size
        "num_matches": num_matches,
        "keypoint_index_to_db": (mkp_idxs, mkp_to_3D_to_db),
    }
    return ret, log


def main(
    reference_sfm: Path | pycolmap.Reconstruction,
    queries: Path,
    retrieval: Path,
    features: Path,
    matches: Path,
    results: Path,
    ransac_thresh: float = 12.0,
    covisibility_clustering: bool = False,
    prepend_camera_name: bool = False,
    config: dict[str, Any] | None = None,
) -> None:
    assert retrieval.exists(), retrieval
    assert features.exists(), features
    assert matches.exists(), matches

    query_list = parse_image_lists(queries, with_intrinsics=True)
    retrieval_dict = parse_retrieval(retrieval)

    logger.info("Reading the 3D model...")
    if not isinstance(reference_sfm, pycolmap.Reconstruction):
        reference_sfm = pycolmap.Reconstruction(reference_sfm)
    db_name_to_id = {img.name: i for i, img in reference_sfm.images.items()}

    merged_config = dict(config or {})
    est_conf = merged_config.get("estimation")
    if est_conf is None or isinstance(est_conf, dict):
        est_dict = dict(est_conf or {})
        ransac_conf = est_dict.get("ransac")
        if ransac_conf is None or isinstance(ransac_conf, dict):
            est_dict["ransac"] = {
                "max_error": ransac_thresh,
                **(ransac_conf or {}),
            }
        merged_config["estimation"] = est_dict
    localizer = QueryLocalizer(reference_sfm, merged_config)

    cam_from_world: dict[str, pycolmap.Rigid3d] = {}
    logs: dict[str, Any] = {
        "features": features,
        "matches": matches,
        "retrieval": retrieval,
        "loc": {},
    }
    logger.info("Starting localization...")
    for qname, qcam in tqdm(query_list):
        if qname not in retrieval_dict:
            logger.warning(f"No images retrieved for query image {qname}. Skipping...")
            continue
        db_names = retrieval_dict[qname]
        db_ids = []
        for n in db_names:
            if n not in db_name_to_id:
                logger.warning(f"Image {n} was retrieved but not in database")
                continue
            db_ids.append(db_name_to_id[n])
        if len(db_ids) == 0:
            logger.warning(
                f"No retrieved images for query {qname} exist in database. Skipping..."
            )
            continue

        if covisibility_clustering:
            clusters = do_covisibility_clustering(db_ids, reference_sfm)
            best_inliers = 0
            best_cluster = None
            logs_clusters = []
            for i, cluster_ids in enumerate(clusters):
                ret, log = pose_from_cluster(
                    localizer, qname, qcam, cluster_ids, features, matches
                )
                if ret is not None and ret["num_inliers"] > best_inliers:
                    best_cluster = i
                    best_inliers = ret["num_inliers"]
                logs_clusters.append(log)
            if best_cluster is not None:
                ret = logs_clusters[best_cluster]["PnP_ret"]
                cam_from_world[qname] = ret["cam_from_world"]
            logs["loc"][qname] = {
                "db": db_ids,
                "best_cluster": best_cluster,
                "log_clusters": logs_clusters,
                "covisibility_clustering": covisibility_clustering,
            }
        else:
            ret, log = pose_from_cluster(
                localizer, qname, qcam, db_ids, features, matches
            )
            if ret is not None:
                cam_from_world[qname] = ret["cam_from_world"]
            else:
                closest = reference_sfm.images[db_ids[0]]
                cam_from_world[qname] = closest.cam_from_world()
            log["covisibility_clustering"] = covisibility_clustering
            logs["loc"][qname] = log

    logger.info(f"Localized {len(cam_from_world)} / {len(query_list)} images.")
    logger.info(f"Writing poses to {results}...")
    write_poses(cam_from_world, results, prepend_camera_name=prepend_camera_name)

    logs_path = f"{results}_logs.pkl"
    logger.info(f"Writing logs to {logs_path}...")
    with open(logs_path, "wb") as f:
        pickle.dump(logs, f)
    logger.info("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference_sfm", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--ransac_thresh", type=float, default=12.0)
    parser.add_argument("--covisibility_clustering", action="store_true")
    parser.add_argument("--prepend_camera_name", action="store_true")
    args = parser.parse_args()
    main(**args.__dict__)
