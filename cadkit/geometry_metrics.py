"""Real 3D geometry similarity metrics (3D IoU & Chamfer Distance).

Aligns a predicted CAD solid to a ground-truth CAD solid using bounding-box
centering and a deterministic search over the 24 proper octahedral (90-degree)
rotations, then computes:

* **Surface Chamfer Distance** (`cd_mm`, `cd_norm`, `cd_sq_norm`) via uniform
  area-weighted triangle sampling of the OCCT tessellation and `scipy.spatial.cKDTree`.
* **3D Volumetric IoU** (`iou_3d`) via exact OCCT B-Rep intersection
  (`shape.intersect`), falling back cleanly to `BRepClass3d_SolidClassifier`
  voxel grid evaluation if the boolean operation fails or produces an anomalous volume.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cadquery as cq
import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Pnt, gp_Trsf
from OCP.TopAbs import TopAbs_IN, TopAbs_ON
from scipy.spatial import cKDTree

__all__ = [
    "compare_shapes",
    "compare_step_files",
]


def _octahedral_rotations() -> List[np.ndarray]:
    """All 24 proper 90-degree rotation matrices (det == +1), identity first."""
    mats: List[np.ndarray] = [np.eye(3, dtype=np.float64)]
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            mat = np.zeros((3, 3), dtype=np.float64)
            for row, (col, sgn) in enumerate(zip(perm, signs)):
                mat[row, col] = sgn
            if abs(np.linalg.det(mat) - 1.0) < 1e-6:
                if not np.allclose(mat, mats[0]):
                    mats.append(mat)
    return mats


_OCTAHEDRAL_ROTATIONS = _octahedral_rotations()


def _bbox_info(shape: cq.Shape) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    bb = shape.BoundingBox()
    center = (float(bb.center.x), float(bb.center.y), float(bb.center.z))
    size = (float(bb.xlen), float(bb.ylen), float(bb.zlen))
    return center, size


def _solid_volume(shape: cq.Shape) -> float:
    try:
        solids = shape.Solids()
        if solids:
            return float(sum(max(0.0, float(s.Volume())) for s in solids))
        return max(0.0, float(shape.Volume()))
    except Exception:  # noqa: BLE001
        return 0.0


def _sample_surface_points(
    shape: cq.Shape, n_points: int = 2048, seed: int = 0
) -> np.ndarray:
    _, size = _bbox_info(shape)
    diag = math.sqrt(sum(s * s for s in size))
    tol = max(diag * 0.005, 1e-3)
    raw_verts, raw_tris = shape.tessellate(tol)
    if not raw_verts or not raw_tris:
        raise ValueError("Empty tessellation")

    verts = np.asarray([[float(v.x), float(v.y), float(v.z)] for v in raw_verts], dtype=np.float64)
    tris = np.asarray(raw_tris, dtype=np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(areas.sum())
    if total_area <= 1e-12:
        return verts[: min(len(verts), n_points)]

    probs = areas / total_area
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(tris), size=n_points, replace=True, p=probs)
    r1 = np.sqrt(rng.random((n_points, 1)))
    r2 = rng.random((n_points, 1))
    pts = (
        (1.0 - r1) * v0[chosen]
        + r1 * (1.0 - r2) * v1[chosen]
        + r1 * r2 * v2[chosen]
    )
    return pts


def _chamfer_distance(pts_a: np.ndarray, pts_b: np.ndarray) -> Tuple[float, float]:
    tree_a = cKDTree(pts_a)
    tree_b = cKDTree(pts_b)
    d_ab, _ = tree_b.query(pts_a)
    d_ba, _ = tree_a.query(pts_b)
    cd_l2 = 0.5 * (float(np.mean(d_ab)) + float(np.mean(d_ba)))
    cd_sq = 0.5 * (float(np.mean(d_ab ** 2)) + float(np.mean(d_ba ** 2)))
    return cd_l2, cd_sq


def _transform_shape(
    shape: cq.Shape, center: Tuple[float, float, float], rot: np.ndarray
) -> cq.Shape:
    shifted = shape.translate((-center[0], -center[1], -center[2]))
    if np.allclose(rot, np.eye(3)):
        return shifted
    trsf = gp_Trsf()
    trsf.SetValues(
        float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2]), 0.0,
        float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2]), 0.0,
        float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2]), 0.0,
    )
    api = BRepBuilderAPI_Transform(shifted.wrapped, trsf, True)
    return cq.Shape(api.Shape())


def _inside_solid_mask(shape: cq.Shape, pts: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(pts), dtype=bool)
    solids = shape.Solids() or [shape]
    for solid in solids:
        bb = solid.BoundingBox()
        eps = 1e-6
        in_box = (
            (pts[:, 0] >= bb.xmin - eps)
            & (pts[:, 0] <= bb.xmax + eps)
            & (pts[:, 1] >= bb.ymin - eps)
            & (pts[:, 1] <= bb.ymax + eps)
            & (pts[:, 2] >= bb.zmin - eps)
            & (pts[:, 2] <= bb.zmax + eps)
            & (~mask)
        )
        idxs = np.nonzero(in_box)[0]
        if len(idxs) == 0:
            continue
        clf = BRepClass3d_SolidClassifier(solid.wrapped)
        for i in idxs:
            clf.Perform(gp_Pnt(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])), 1e-6)
            if clf.State() in (TopAbs_IN, TopAbs_ON):
                mask[i] = True
    return mask


def _voxel_iou(pred_shape: cq.Shape, gt_shape: cq.Shape, grid_n: int = 20) -> float:
    bb_p = pred_shape.BoundingBox()
    bb_g = gt_shape.BoundingBox()
    xmin = min(bb_p.xmin, bb_g.xmin)
    xmax = max(bb_p.xmax, bb_g.xmax)
    ymin = min(bb_p.ymin, bb_g.ymin)
    ymax = max(bb_p.ymax, bb_g.ymax)
    zmin = min(bb_p.zmin, bb_g.zmin)
    zmax = max(bb_p.zmax, bb_g.zmax)
    if xmax <= xmin or ymax <= ymin or zmax <= zmin:
        return 0.0

    xs = np.linspace(xmin, xmax, grid_n + 2)[1:-1]
    ys = np.linspace(ymin, ymax, grid_n + 2)[1:-1]
    zs = np.linspace(zmin, zmax, grid_n + 2)[1:-1]
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    in_p = _inside_solid_mask(pred_shape, pts)
    in_g = _inside_solid_mask(gt_shape, pts)
    union = int(np.count_nonzero(in_p | in_g))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(in_p & in_g))
    return float(inter / union)


def _compute_iou(pred_aligned: cq.Shape, gt_centered: cq.Shape) -> Tuple[float, str]:
    vol_p = _solid_volume(pred_aligned)
    vol_g = _solid_volume(gt_centered)
    if vol_p <= 1e-9 or vol_g <= 1e-9:
        return 0.0, "zero_volume"
    try:
        inter = pred_aligned.intersect(gt_centered)
        inter_vol = _solid_volume(inter)
        denom = vol_p + vol_g - inter_vol
        min_vol = min(vol_p, vol_g)
        if 0.0 <= inter_vol <= min_vol * 1.02 and denom > 1e-9:
            return float(min(1.0, max(0.0, inter_vol / denom))), "brep"
    except Exception:  # noqa: BLE001
        pass
    return _voxel_iou(pred_aligned, gt_centered, grid_n=20), "voxel"


def compare_shapes(
    pred_shape: cq.Shape,
    gt_shape: cq.Shape,
    *,
    n_points: int = 2048,
    align_rotation: bool = True,
) -> Dict[str, Any]:
    """Compare two OCCT/CadQuery shapes using 3D IoU and surface Chamfer Distance."""
    pred_center, pred_size = _bbox_info(pred_shape)
    gt_center, gt_size = _bbox_info(gt_shape)
    gt_diag = math.sqrt(sum(s * s for s in gt_size)) or 1.0

    vol_p = _solid_volume(pred_shape)
    vol_g = _solid_volume(gt_shape)
    volume_ratio = (
        float(min(vol_p, vol_g) / max(vol_p, vol_g))
        if max(vol_p, vol_g) > 1e-9
        else 0.0
    )

    ps = sorted(pred_size)
    gs = sorted(gt_size)
    bbox_sorted_rel_err = float(
        max(abs(a - b) / max(b, 1e-6) for a, b in zip(ps, gs))
    )

    pts_p_raw = _sample_surface_points(pred_shape, n_points=n_points, seed=0)
    pts_g_raw = _sample_surface_points(gt_shape, n_points=n_points, seed=1)
    cd_raw_mm, _ = _chamfer_distance(pts_p_raw, pts_g_raw)

    pts_p = pts_p_raw - np.asarray(pred_center, dtype=np.float64)
    pts_g = pts_g_raw - np.asarray(gt_center, dtype=np.float64)

    rotations = _OCTAHEDRAL_ROTATIONS if align_rotation else [_OCTAHEDRAL_ROTATIONS[0]]
    best_idx = 0
    best_rot = rotations[0]
    best_cd_mm = float("inf")
    best_cd_sq = float("inf")
    for idx, rot in enumerate(rotations):
        rotated = pts_p @ rot.T
        cd_l2, cd_sq = _chamfer_distance(rotated, pts_g)
        if cd_l2 < best_cd_mm:
            best_cd_mm = cd_l2
            best_cd_sq = cd_sq
            best_idx = idx
            best_rot = rot

    pred_aligned = _transform_shape(pred_shape, pred_center, best_rot)
    gt_centered = _transform_shape(gt_shape, gt_center, _OCTAHEDRAL_ROTATIONS[0])
    iou_3d, iou_method = _compute_iou(pred_aligned, gt_centered)

    return {
        "iou_3d": round(float(iou_3d), 6),
        "iou_method": iou_method,
        "cd_mm": round(float(best_cd_mm), 6),
        "cd_norm": round(float(best_cd_mm / gt_diag), 6),
        "cd_sq_norm": round(float(best_cd_sq / (gt_diag * gt_diag)), 6),
        "cd_raw_mm": round(float(cd_raw_mm), 6),
        "volume_ratio": round(volume_ratio, 6),
        "pred_volume": round(vol_p, 6),
        "gt_volume": round(vol_g, 6),
        "gt_diag": round(gt_diag, 6),
        "bbox_sorted_rel_err": round(bbox_sorted_rel_err, 6),
        "best_rotation_index": best_idx,
        "aligned": bool(align_rotation),
    }


def compare_step_files(
    pred_step: Path,
    gt_step: Path,
    *,
    n_points: int = 2048,
    align_rotation: bool = True,
) -> Dict[str, Any]:
    """Load two STEP files and compute 3D IoU and Chamfer Distance."""
    pred_shape = cq.importers.importStep(str(pred_step)).val()
    gt_shape = cq.importers.importStep(str(gt_step)).val()
    return compare_shapes(
        pred_shape,
        gt_shape,
        n_points=n_points,
        align_rotation=align_rotation,
    )
