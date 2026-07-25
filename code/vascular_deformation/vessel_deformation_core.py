from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    convolve,
    distance_transform_edt,
    generate_binary_structure,
    label,
)
from scipy.spatial import ConvexHull, QhullError, cKDTree
from skimage.measure import marching_cubes, mesh_surface_area
from skimage.morphology import skeletonize

from centerline_contact_metrics import (
    CenterlineContactConfig,
    _longest_path_coords,
    compute_centerline_orthogonal_contact_metrics,
    extract_centerline_points,
)
from centerline_deformation_metrics import (
    CenterlineDeformationConfig,
    compute_centerline_orthogonal_deformation_metrics,
)
from paper_vdg import (
    PaperVDGMeasurement,
    VDG3_AXIS_DISTORTION_RATIO,
    VDG3_DIAMETER_LOSS_RATIO,
    VDG3_INDENTATION_DEPTH_RATIO,
    VDG3_KINK_ANGLE_DEG,
    VDG3_WALL_IRREGULARITY_RATIO,
    VDG4_AXIS_DISTORTION_RATIO,
    VDG4_DIAMETER_LOSS_RATIO,
    VDG4_INDENTATION_DEPTH_RATIO,
    VDG4_KINK_ANGLE_DEG,
    VDG4_LONG_SEGMENT_MM,
    VDG4_WALL_IRREGULARITY_RATIO,
    derive_paper_vdg_grade,
)


VESSEL_LABEL_MAP: dict[int, str] = {
    2: "PV",
    3: "SMA",
    9: "CA",
    10: "CHA",
}

CORE_VESSELS = {"PV", "SMV", "SMPV_confluence", "SMA", "CA", "CHA"}
EXTENDED_VESSELS = {"SMV_jejunal_trunk", "SA", "GDA", "PHA", "IPDA"}
REFERENCE_VESSELS = {"AA"}
DERIVED_VESSEL_ORDER = ["SMV", "SMPV_confluence"]

SPECIAL_CONFLUENCE_VESSELS = {"PV", "SMV", "SMV_jejunal_trunk", "SMPV_confluence"}
TEARDROP_PRIORITY_VESSELS = {"PV", "SMV", "SMV_jejunal_trunk", "SMPV_confluence"}


@dataclass(frozen=True)
class VesselDeformationConfig:
    contact_tolerance_mm: float = 1.5
    near_contact_threshold_mm: float = 3.0
    surface_segment_extension_mm: float = 20.0
    reference_offset_mm: float = 20.0
    min_reference_voxels: int = 10
    min_local_voxels: int = 3


WALL_IRREGULARITY_ANGLE_STEP_DEG = 10.0


MAIN_FIELDS = [
    "vessel_name",
    "vessel_tier",
    "raw_min_distance_mm",
    "min_distance_mm",
    "vessel_contact_status",
    "circumferential_contact_angle_deg",
    "axial_contact_length_mm",
    "total_contact_length_mm",
    "contact_surface_area_mm2",
    "vessel_surface_involved_ratio_pct",
    "vessel_deformity",
    "vessel_narrowing",
    "vessel_narrowing_ratio_pct",
    "vessel_occlusion",
    "legacy_wall_irregularity_binary_flag",
    "teardrop_deformity",
    "contact_pattern",
    "interface_plane_count",
    "centerline_available_flag",
    "centerline_length_mm",
    "centerline_component_count",
    "centerline_component_used_count",
    "centerline_sample_step_mm",
    "orthogonal_plane_spacing_mm",
    "orthogonal_plane_radius_mm",
    "valid_orthogonal_plane_count",
    "contact_plane_count_centerline",
    "max_angle_centerline_s_mm",
    "contact_focus_count",
    "total_contact_angle_deg",
    "contact_angle_focus_count",
    "contact_gap_merge_mm",
    "near_contact_angle_deg",
    "near_contact_axial_length_mm",
    "near_contact_total_length_mm",
    "angle_measurement_method",
    "length_measurement_method",
    "centerline_error_message",
    "valid_deformation_plane_count",
    "reference_diameter_mm",
    "local_min_diameter_mm",
    "teardrop_eccentricity",
    "teardrop_tumor_facing_concavity",
    "teardrop_slitlike_tumor_facing_concavity",
    "centerline_deformation_error_message",
    "vessel_segment_involved",
    "vessel_reconstructable",
    "reconstructability_basis",
    "deformation_assessable",
    "deformation_grade",
    "deformation_type",
    "deformation_contact_coupling",
    "deformation_length_mm",
    "max_lumen_area_loss_pct",
    "max_diameter_loss_pct",
    "min_axis_ratio",
    "min_circularity",
    "wall_irregularity_ratio",
    "max_indentation_depth_ratio",
    "teardrop_quantitative_flag",
    "centerline_displacement_mm",
    "kink_angle_deg",
    "branch_or_confluence_deformation",
    "deformation_reconstructability_impact",
    "deformation_confidence",
    "deformation_response_after_nat",
    "uncertainty_reason",
    "algorithm_version",
    "measurement_method",
    "error_message",
]


def _empty_result(vessel_name: str) -> dict[str, float | int | str]:
    result: dict[str, float | int | str] = {
        "vessel_name": vessel_name,
        "vessel_tier": _vessel_tier(vessel_name),
        "vessel_segment_involved": "NA",
        "vessel_reconstructable": float("nan"),
        "reconstructability_basis": "",
        "deformation_response_after_nat": float("nan"),
        "uncertainty_reason": "",
        "deformation_type": "",
        "contact_pattern": "none",
        "algorithm_version": "pdac_ct_mask_feature_extraction_public_v2",
        "measurement_method": "mask_proxy_feature_extraction_v2",
        "error_message": "",
    }
    for field in MAIN_FIELDS:
        if field in result:
            continue
        if field in {
            "vessel_contact_status",
            "vessel_deformity",
            "vessel_narrowing",
            "vessel_occlusion",
            "legacy_wall_irregularity_binary_flag",
            "teardrop_deformity",
            "deformation_assessable",
            "deformation_grade",
            "deformation_contact_coupling",
            "teardrop_quantitative_flag",
            "branch_or_confluence_deformation",
            "deformation_reconstructability_impact",
            "deformation_confidence",
            "interface_plane_count",
        }:
            result[field] = float("nan")
        else:
            result[field] = float("nan")
    return result


def _mark_not_assessable(
    result: dict[str, float | int | str],
    uncertainty_reason: str,
    error_message: str | None = None,
) -> dict[str, float | int | str]:
    result["deformation_assessable"] = 0
    result["deformation_grade"] = 9
    result["branch_or_confluence_deformation"] = 0
    result["deformation_reconstructability_impact"] = float("nan")
    result["vessel_reconstructable"] = float("nan")
    result["reconstructability_basis"] = "not_assessable"
    result["deformation_confidence"] = 1
    result["uncertainty_reason"] = uncertainty_reason
    result["error_message"] = error_message if error_message is not None else uncertainty_reason
    return result


def _as_bool(mask: np.ndarray | None) -> np.ndarray | None:
    if mask is None:
        return None
    return np.asarray(mask) > 0


def _vessel_tier(vessel_name: str) -> str:
    if vessel_name in CORE_VESSELS:
        return "core"
    if vessel_name in EXTENDED_VESSELS:
        return "extended"
    if vessel_name in REFERENCE_VESSELS:
        return "reference"
    return "other"


def _spacing_xyz_to_zyx(spacing_xyz_mm: tuple[float, float, float]) -> tuple[float, float, float]:
    sx, sy, sz = spacing_xyz_mm
    return sz, sy, sx


def _phys_coords_zyx(coords_zyx: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> np.ndarray:
    sz, sy, sx = _spacing_xyz_to_zyx(spacing_xyz_mm)
    return coords_zyx.astype(np.float64) * np.asarray([sz, sy, sx], dtype=np.float64)


def _projection_length_mm(coords_zyx: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> float:
    if coords_zyx.shape[0] < 2:
        return 0.0
    pts = _phys_coords_zyx(coords_zyx, spacing_xyz_mm)
    centered = pts - pts.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    proj = centered @ axis
    return float(proj.max() - proj.min())


def _principal_axis(coords_zyx: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    pts = _phys_coords_zyx(coords_zyx, spacing_xyz_mm)
    center = pts.mean(axis=0)
    centered = pts - center
    if pts.shape[0] < 2:
        return center, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    norm = np.linalg.norm(axis)
    if norm == 0:
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        axis = axis / norm
    return center, axis


def _angle_between_axes_deg(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    cosv = abs(float(np.dot(a, b) / denom))
    cosv = min(1.0, max(-1.0, cosv))
    return float(np.degrees(np.arccos(cosv)))


def _point_line_max_distance_mm(
    coords_zyx: np.ndarray,
    line_point_mm: np.ndarray,
    line_axis: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
) -> float:
    if coords_zyx.shape[0] == 0:
        return 0.0
    pts = _phys_coords_zyx(coords_zyx, spacing_xyz_mm)
    diffs = pts - line_point_mm
    cross = np.cross(diffs, line_axis)
    return float(np.linalg.norm(cross, axis=1).max())


def _mesh_faces_from_mask(mask: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=_spacing_xyz_to_zyx(spacing_xyz_mm))
    verts -= np.asarray(_spacing_xyz_to_zyx(spacing_xyz_mm), dtype=np.float64)
    return verts, faces


def _triangle_areas_mm2(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = verts[faces]
    return 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )


def _smooth_closed_mesh_vertices(
    verts: np.ndarray,
    faces: np.ndarray,
    iterations: int = 2,
    relaxation: float = 0.15,
) -> np.ndarray:
    if verts.shape[0] < 20 or faces.size == 0 or iterations <= 0:
        return verts
    neighbours: list[set[int]] = [set() for _ in range(verts.shape[0])]
    for a, b, c in faces:
        neighbours[int(a)].update((int(b), int(c)))
        neighbours[int(b)].update((int(a), int(c)))
        neighbours[int(c)].update((int(a), int(b)))
    out = verts.astype(np.float64, copy=True)
    for _ in range(iterations):
        updated = out.copy()
        for idx, nb in enumerate(neighbours):
            if not nb:
                continue
            mean_nb = out[list(nb)].mean(axis=0)
            updated[idx] = (1.0 - relaxation) * out[idx] + relaxation * mean_nb
        out = updated
    return out


def _surface_mesh_from_mask(
    mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    *,
    smooth: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = _mesh_faces_from_mask(mask, spacing_xyz_mm)
    if smooth:
        verts = _smooth_closed_mesh_vertices(verts, faces)
    return verts, faces


def _point_to_segment_distances_mm(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = np.sum(ab * ab, axis=1)
    denom = np.where(denom > 0.0, denom, 1.0)
    t = np.sum((points - a) * ab, axis=1) / denom
    t = np.clip(t, 0.0, 1.0)
    closest = a + t[:, None] * ab
    return np.linalg.norm(points - closest, axis=1)


def _point_to_triangle_distances_mm(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a = triangles[:, 0, :]
    b = triangles[:, 1, :]
    c = triangles[:, 2, :]
    ab = b - a
    ac = c - a
    ap = points - a
    normals = np.cross(ab, ac)
    normal_norm = np.linalg.norm(normals, axis=1)
    valid = normal_norm > 0.0

    edge_dist = np.minimum(
        _point_to_segment_distances_mm(points, a, b),
        np.minimum(
            _point_to_segment_distances_mm(points, b, c),
            _point_to_segment_distances_mm(points, c, a),
        ),
    )
    if not np.any(valid):
        return edge_dist

    n_unit = np.zeros_like(normals)
    n_unit[valid] = normals[valid] / normal_norm[valid, None]
    signed_plane = np.sum(ap * n_unit, axis=1)
    projected = points - signed_plane[:, None] * n_unit

    dot00 = np.sum(ac * ac, axis=1)
    dot01 = np.sum(ac * ab, axis=1)
    dot02 = np.sum(ac * (projected - a), axis=1)
    dot11 = np.sum(ab * ab, axis=1)
    dot12 = np.sum(ab * (projected - a), axis=1)
    denom = dot00 * dot11 - dot01 * dot01
    valid_bary = np.abs(denom) > 1e-12
    inv = np.zeros_like(denom)
    inv[valid_bary] = 1.0 / denom[valid_bary]
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    inside = valid & valid_bary & (u >= -1e-9) & (v >= -1e-9) & ((u + v) <= 1.0 + 1e-9)
    return np.where(inside, np.abs(signed_plane), edge_dist)


def _nearest_face_assignments(
    source_points_mm: np.ndarray,
    target_verts_mm: np.ndarray,
    target_faces: np.ndarray,
    *,
    candidate_count: int = 24,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    if source_points_mm.size == 0 or target_faces.size == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float64)
    triangles = target_verts_mm[target_faces]
    face_centers = triangles.mean(axis=1)
    tree = cKDTree(face_centers)
    k = min(int(candidate_count), int(face_centers.shape[0]))
    best_faces = np.empty(source_points_mm.shape[0], dtype=np.int64)
    best_distances = np.empty(source_points_mm.shape[0], dtype=np.float64)
    for start in range(0, source_points_mm.shape[0], chunk_size):
        stop = min(start + chunk_size, source_points_mm.shape[0])
        points = source_points_mm[start:stop]
        _, candidates = tree.query(points, k=k)
        candidates = np.asarray(candidates, dtype=np.int64)
        if candidates.ndim == 1:
            candidates = candidates[:, None]
        flat_points = np.repeat(points, candidates.shape[1], axis=0)
        flat_tris = triangles[candidates.reshape(-1)]
        distances = _point_to_triangle_distances_mm(flat_points, flat_tris).reshape(points.shape[0], candidates.shape[1])
        best_local = np.argmin(distances, axis=1)
        rows = np.arange(points.shape[0])
        best_faces[start:stop] = candidates[rows, best_local]
        best_distances[start:stop] = distances[rows, best_local]
    return best_faces, best_distances


def _face_indices_to_vessel_mask(
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    verts_mm: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
) -> np.ndarray:
    vessel = vessel_mask.astype(bool, copy=False)
    out = np.zeros_like(vessel, dtype=bool)
    if face_indices.size == 0 or not np.any(vessel):
        return out
    face_indices = np.unique(face_indices.astype(np.int64, copy=False))
    face_points = verts_mm[faces[face_indices]]
    query_points = np.vstack([face_points.reshape(-1, 3), face_points.mean(axis=1)])
    vessel_coords = np.argwhere(vessel)
    vessel_points = _phys_coords_zyx(vessel_coords, spacing_xyz_mm)
    nearest = cKDTree(vessel_points).query(query_points, k=1)[1]
    selected = vessel_coords[np.unique(nearest)]
    out[tuple(selected.T)] = True
    return out


def _project_faces_to_centerline_lengths(
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    verts_mm: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
    *,
    sample_step_mm: float = 1.0,
    gap_merge_mm: float = 2.0,
) -> dict[str, float | int | str]:
    result: dict[str, float | int | str] = {
        "axial_contact_length_mm": 0.0,
        "total_contact_length_mm": 0.0,
        "contact_focus_count": 0,
        "length_measurement_method": "surface_contact_face_centerline_projection",
        "centerline_projection_error_message": "",
    }
    if face_indices.size == 0:
        return result
    try:
        points_mm, _ = extract_centerline_points(vessel_mask, spacing_xyz_mm, sample_step_mm=sample_step_mm)
        if points_mm.shape[0] < 2:
            raise ValueError("centerline_too_short")
        seg = np.linalg.norm(np.diff(points_mm, axis=0), axis=1)
        s_mm = np.concatenate([[0.0], np.cumsum(seg)])
        face_centers = verts_mm[faces[np.unique(face_indices.astype(np.int64))]].mean(axis=1)
        nearest_idx = cKDTree(points_mm).query(face_centers, k=1)[1]
        active = np.zeros(points_mm.shape[0], dtype=bool)
        active[np.unique(nearest_idx)] = True
        active = _merge_short_linear_gaps(active, s_mm, max_gap_mm=gap_merge_mm)
        lengths = [_centerline_run_length_mm(s_mm, start, end, sample_step_mm) for start, end in _true_linear_runs(active)]
        result["contact_focus_count"] = int(len(lengths))
        result["axial_contact_length_mm"] = float(max(lengths) if lengths else 0.0)
        result["total_contact_length_mm"] = float(sum(lengths))
    except Exception as exc:
        result["centerline_projection_error_message"] = f"{type(exc).__name__}: {exc}"
    return result


def _merge_short_linear_gaps(active: np.ndarray, s_mm: np.ndarray, max_gap_mm: float) -> np.ndarray:
    merged = active.copy()
    n = int(len(merged))
    i = 0
    while i < n:
        if merged[i]:
            i += 1
            continue
        start = i
        while i < n and not merged[i]:
            i += 1
        end = i
        if start == 0 or end == n:
            continue
        if float(s_mm[end] - s_mm[start - 1]) <= max_gap_mm:
            merged[start:end] = True
    return merged


def _true_linear_runs(active: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    i = 0
    n = int(len(active))
    while i < n:
        if not active[i]:
            i += 1
            continue
        start = i
        while i + 1 < n and active[i + 1]:
            i += 1
        runs.append((start, i))
        i += 1
    return runs


def _centerline_run_length_mm(s_mm: np.ndarray, start: int, end: int, sample_step_mm: float) -> float:
    if end < start:
        return 0.0
    if s_mm.size >= 2:
        step = float(np.median(np.diff(s_mm)))
    else:
        step = float(sample_step_mm)
    return float(s_mm[end] - s_mm[start] + step)


def _surface_contact_geometry(
    tumor_mask: np.ndarray,
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    *,
    contact_tolerance_mm: float = 1.5,
    near_contact_threshold_mm: float = 3.0,
) -> dict[str, object]:
    vessel = vessel_mask.astype(bool, copy=False)
    tumor = tumor_mask.astype(bool, copy=False)
    empty = {
        "raw_min_distance_mm": float("inf"),
        "min_distance_mm": float("inf"),
        "contact_surface_area_mm2": 0.0,
        "contact_mask": np.zeros_like(vessel, dtype=bool),
        "near_mask": np.zeros_like(vessel, dtype=bool),
        "contact_face_indices": np.zeros((0,), dtype=np.int64),
        "near_face_indices": np.zeros((0,), dtype=np.int64),
        "vessel_verts_mm": np.zeros((0, 3), dtype=np.float64),
        "vessel_faces": np.zeros((0, 3), dtype=np.int64),
        "surface_measurement_method": "surface_mesh_unavailable",
    }
    if not np.any(vessel) or not np.any(tumor):
        return empty

    vessel_verts, vessel_faces = _surface_mesh_from_mask(vessel, spacing_xyz_mm, smooth=True)
    tumor_verts, tumor_faces = _surface_mesh_from_mask(tumor, spacing_xyz_mm, smooth=True)
    if vessel_faces.size == 0 or tumor_faces.size == 0:
        return empty

    assigned_vessel_faces, tumor_to_vessel_dist = _nearest_face_assignments(tumor_verts, vessel_verts, vessel_faces)
    _, vessel_to_tumor_dist = _nearest_face_assignments(vessel_verts, tumor_verts, tumor_faces)
    raw_min_distance_mm = float(
        min(
            float(tumor_to_vessel_dist.min()) if tumor_to_vessel_dist.size else float("inf"),
            float(vessel_to_tumor_dist.min()) if vessel_to_tumor_dist.size else float("inf"),
        )
    )
    contact_source = tumor_to_vessel_dist <= contact_tolerance_mm
    near_source = (tumor_to_vessel_dist > contact_tolerance_mm) & (tumor_to_vessel_dist <= near_contact_threshold_mm)
    contact_faces = np.unique(assigned_vessel_faces[contact_source]).astype(np.int64)
    near_faces = np.unique(assigned_vessel_faces[near_source]).astype(np.int64)
    near_or_contact_faces = np.unique(assigned_vessel_faces[tumor_to_vessel_dist <= near_contact_threshold_mm]).astype(np.int64)
    areas = _triangle_areas_mm2(vessel_verts, vessel_faces)
    contact_mask = _face_indices_to_vessel_mask(vessel, spacing_xyz_mm, vessel_verts, vessel_faces, contact_faces)
    near_mask = _face_indices_to_vessel_mask(vessel, spacing_xyz_mm, vessel_verts, vessel_faces, near_or_contact_faces)
    return {
        "raw_min_distance_mm": raw_min_distance_mm,
        "min_distance_mm": 0.0 if raw_min_distance_mm <= contact_tolerance_mm else raw_min_distance_mm,
        "contact_surface_area_mm2": float(areas[contact_faces].sum()) if contact_faces.size else 0.0,
        "contact_mask": contact_mask,
        "near_mask": near_mask,
        "contact_face_indices": contact_faces,
        "near_face_indices": near_faces,
        "vessel_verts_mm": vessel_verts,
        "vessel_faces": vessel_faces,
        "surface_measurement_method": "tumor_vertex_to_vessel_face_surface_mesh",
    }


def _contact_area_mm2(
    tumor_mask: np.ndarray,
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    tolerance_mm: float = 1.5,
) -> float:
    return float(
        _surface_contact_geometry(
            tumor_mask,
            vessel_mask,
            spacing_xyz_mm,
            contact_tolerance_mm=tolerance_mm,
            near_contact_threshold_mm=tolerance_mm,
        )["contact_surface_area_mm2"]
    )


def _surface_area_mm2(mask: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> float:
    verts, faces = _mesh_faces_from_mask(mask, spacing_xyz_mm)
    return float(mesh_surface_area(verts, faces))


def _local_surface_segment_mask(
    vessel_mask: np.ndarray,
    contact_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    extension_mm: float = 20.0,
) -> np.ndarray:
    vessel = np.asarray(vessel_mask) > 0
    contact = np.asarray(contact_mask) > 0
    if not np.any(vessel):
        return vessel
    if not np.any(contact & vessel):
        return vessel

    try:
        centerline_points, _ = extract_centerline_points(vessel, spacing_xyz_mm, sample_step_mm=1.0)
        if centerline_points.shape[0] >= 2:
            seg = np.linalg.norm(np.diff(centerline_points, axis=0), axis=1)
            s_mm = np.concatenate([[0.0], np.cumsum(seg)])
            vessel_coords = np.argwhere(vessel)
            contact_coords = np.argwhere(contact & vessel)
            vessel_pts = _phys_coords_zyx(vessel_coords, spacing_xyz_mm)
            contact_pts = _phys_coords_zyx(contact_coords, spacing_xyz_mm)
            tree = cKDTree(centerline_points)
            vessel_idx = tree.query(vessel_pts, k=1)[1]
            contact_idx = tree.query(contact_pts, k=1)[1]
            contact_s = s_mm[contact_idx]
            lower = float(contact_s.min() - extension_mm)
            upper = float(contact_s.max() + extension_mm)

            branch = _skeleton_branchpoint_mask(vessel)
            if np.any(branch):
                branch_coords = np.argwhere(branch)
                branch_pts = _phys_coords_zyx(branch_coords, spacing_xyz_mm)
                branch_idx = tree.query(branch_pts, k=1)[1]
                branch_s = s_mm[branch_idx]
                branch_guard_mm = 0.5 * min(float(v) for v in spacing_xyz_mm)
                above = branch_s[branch_s > contact_s.max()]
                below = branch_s[branch_s < contact_s.min()]
                if above.size:
                    nearest_above = float(above.min())
                    if nearest_above - float(contact_s.max()) <= extension_mm:
                        upper = min(upper, float(np.nextafter(nearest_above - branch_guard_mm, -np.inf)))
                if below.size:
                    nearest_below = float(below.max())
                    if float(contact_s.min()) - nearest_below <= extension_mm:
                        lower = max(lower, float(np.nextafter(nearest_below + branch_guard_mm, np.inf)))

            vessel_s = s_mm[vessel_idx]
            local = np.zeros_like(vessel, dtype=bool)
            local_coords = vessel_coords[(vessel_s >= lower) & (vessel_s <= upper)]
            local[tuple(local_coords.T)] = True
            prune_points = _main_skeleton_path_points(vessel, spacing_xyz_mm)
            if prune_points.shape[0] < 2:
                prune_points = centerline_points
            return _remove_tributary_voxels_near_centerline(local, vessel, prune_points, spacing_xyz_mm)
    except Exception:
        pass

    vessel_coords = np.argwhere(vessel)
    contact_coords = np.argwhere(contact & vessel)
    _, vessel_axis = _principal_axis(vessel_coords, spacing_xyz_mm)
    vessel_pts = _phys_coords_zyx(vessel_coords, spacing_xyz_mm)
    contact_pts = _phys_coords_zyx(contact_coords, spacing_xyz_mm)
    origin = contact_pts.mean(axis=0)
    vessel_s = (vessel_pts - origin) @ vessel_axis
    contact_s = (contact_pts - origin) @ vessel_axis
    lower = float(contact_s.min() - extension_mm)
    upper = float(contact_s.max() + extension_mm)
    branch = _skeleton_branchpoint_mask(vessel)
    if np.any(branch):
        branch_coords = np.argwhere(branch)
        branch_pts = _phys_coords_zyx(branch_coords, spacing_xyz_mm)
        branch_s = (branch_pts - origin) @ vessel_axis
        branch_guard_mm = 0.5 * min(float(v) for v in spacing_xyz_mm)
        above = branch_s[branch_s > contact_s.max()]
        below = branch_s[branch_s < contact_s.min()]
        if above.size:
            nearest_above = float(above.min())
            if nearest_above - float(contact_s.max()) <= extension_mm:
                upper = min(upper, float(np.nextafter(nearest_above - branch_guard_mm, -np.inf)))
        if below.size:
            nearest_below = float(below.max())
            if float(contact_s.min()) - nearest_below <= extension_mm:
                lower = max(lower, float(np.nextafter(nearest_below + branch_guard_mm, np.inf)))

    local = np.zeros_like(vessel, dtype=bool)
    local_coords = vessel_coords[(vessel_s >= lower) & (vessel_s <= upper)]
    local[tuple(local_coords.T)] = True
    return _remove_tributary_voxels_near_axis(local, vessel, origin, vessel_axis, spacing_xyz_mm)


def _remove_tributary_voxels_near_centerline(
    local_mask: np.ndarray,
    vessel_mask: np.ndarray,
    centerline_points_mm: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
) -> np.ndarray:
    local = local_mask.astype(bool, copy=True)
    if not np.any(local) or centerline_points_mm.shape[0] < 2:
        return local
    vessel = vessel_mask.astype(bool, copy=False)
    local_coords = np.argwhere(local)
    local_pts = _phys_coords_zyx(local_coords, spacing_xyz_mm)
    tree = cKDTree(centerline_points_mm)
    distances, nearest_idx = tree.query(local_pts, k=1)
    dist_inside = distance_transform_edt(vessel, sampling=_spacing_xyz_to_zyx(spacing_xyz_mm))
    centerline_vox = np.rint(centerline_points_mm / np.asarray(_spacing_xyz_to_zyx(spacing_xyz_mm), dtype=np.float64)).astype(int)
    centerline_vox = np.clip(centerline_vox, 0, np.asarray(vessel.shape) - 1)
    centerline_radii = dist_inside[tuple(centerline_vox.T)]
    radius_guard_mm = 0.5 * min(float(v) for v in spacing_xyz_mm)
    allowed_radius = np.maximum(radius_guard_mm, centerline_radii[nearest_idx] - radius_guard_mm) + radius_guard_mm
    keep = distances <= allowed_radius
    pruned = np.zeros_like(local, dtype=bool)
    kept_coords = local_coords[keep]
    if kept_coords.size:
        pruned[tuple(kept_coords.T)] = True
    if np.any(pruned):
        return _remove_small_skeleton_side_branches(pruned, vessel, spacing_xyz_mm)
    return local


def _remove_small_skeleton_side_branches(
    local_mask: np.ndarray,
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
) -> np.ndarray:
    local = local_mask.astype(bool, copy=True)
    if not np.any(local):
        return local
    vessel = vessel_mask.astype(bool, copy=False)
    skeleton = skeletonize(vessel)
    branchpoints = _skeleton_branchpoint_mask(vessel)
    skeleton_wo_branch = skeleton & ~branchpoints
    lab, num = label(skeleton_wo_branch, structure=generate_binary_structure(3, 2))
    if num <= 1:
        return local
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    max_count = int(counts.max(initial=0))
    if max_count == 0:
        return local
    min_keep_count = max(3, int(math.ceil(0.20 * max_count)))
    keep_labels = {int(idx) for idx, count in enumerate(counts) if idx != 0 and int(count) >= min_keep_count}
    if not keep_labels:
        keep_labels = {int(np.argmax(counts))}
    sk_coords = np.argwhere(skeleton_wo_branch)
    if sk_coords.size == 0:
        return local
    sk_labels = lab[tuple(sk_coords.T)]
    sk_points = _phys_coords_zyx(sk_coords, spacing_xyz_mm)
    local_coords = np.argwhere(local)
    local_points = _phys_coords_zyx(local_coords, spacing_xyz_mm)
    nearest = cKDTree(sk_points).query(local_points, k=1)[1]
    keep = np.asarray([int(sk_labels[idx]) in keep_labels for idx in nearest], dtype=bool)
    pruned = np.zeros_like(local, dtype=bool)
    kept_coords = local_coords[keep]
    if kept_coords.size:
        pruned[tuple(kept_coords.T)] = True
    if np.any(pruned):
        return pruned
    return local


def _main_skeleton_path_points(
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
) -> np.ndarray:
    try:
        skeleton = skeletonize(vessel_mask.astype(bool, copy=False))
        if not np.any(skeleton):
            return np.zeros((0, 3), dtype=np.float64)
        path_vox = _longest_path_coords(skeleton, spacing_xyz_mm)
        if path_vox.shape[0] < 2:
            return np.zeros((0, 3), dtype=np.float64)
        return _phys_coords_zyx(path_vox, spacing_xyz_mm)
    except Exception:
        return np.zeros((0, 3), dtype=np.float64)


def _remove_tributary_voxels_near_axis(
    local_mask: np.ndarray,
    vessel_mask: np.ndarray,
    axis_origin_mm: np.ndarray,
    axis_direction: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
) -> np.ndarray:
    local = local_mask.astype(bool, copy=True)
    if not np.any(local):
        return local
    vessel = vessel_mask.astype(bool, copy=False)
    coords = np.argwhere(local)
    pts = _phys_coords_zyx(coords, spacing_xyz_mm)
    axis = axis_direction / max(float(np.linalg.norm(axis_direction)), 1e-12)
    diffs = pts - axis_origin_mm
    projected = axis_origin_mm[None, :] + (diffs @ axis)[:, None] * axis[None, :]
    distances = np.linalg.norm(pts - projected, axis=1)
    dist_inside = distance_transform_edt(vessel, sampling=_spacing_xyz_to_zyx(spacing_xyz_mm))
    local_radii = dist_inside[local]
    radius_guard_mm = 0.5 * min(float(v) for v in spacing_xyz_mm)
    allowed_radius = np.maximum(radius_guard_mm, local_radii - radius_guard_mm) + radius_guard_mm
    keep = distances <= allowed_radius
    pruned = np.zeros_like(local, dtype=bool)
    kept_coords = coords[keep]
    if kept_coords.size:
        pruned[tuple(kept_coords.T)] = True
    if np.any(pruned):
        return _remove_small_skeleton_side_branches(pruned, vessel, spacing_xyz_mm)
    return local


def _skeleton_branchpoint_mask(vessel_mask: np.ndarray) -> np.ndarray:
    vessel = np.asarray(vessel_mask) > 0
    if not np.any(vessel):
        return vessel
    skeleton = skeletonize(vessel)
    if not np.any(skeleton):
        return np.zeros_like(vessel, dtype=bool)
    kernel = np.ones((3, 3, 3), dtype=np.int16)
    kernel[1, 1, 1] = 0
    neighbor_count = convolve(skeleton.astype(np.int16), kernel, mode="constant", cval=0)
    return skeleton & (neighbor_count >= 3)


def _reference_segment_mask(
    vessel_mask: np.ndarray,
    contact_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    min_offset_mm: float = 20.0,
) -> np.ndarray:
    vessel = np.asarray(vessel_mask) > 0
    contact = (np.asarray(contact_mask) > 0) & vessel
    if not np.any(vessel):
        return vessel
    if not np.any(contact):
        return vessel

    vessel_coords = np.argwhere(vessel)
    contact_coords = np.argwhere(contact)
    _, vessel_axis = _principal_axis(vessel_coords, spacing_xyz_mm)
    vessel_pts = _phys_coords_zyx(vessel_coords, spacing_xyz_mm)
    contact_pts = _phys_coords_zyx(contact_coords, spacing_xyz_mm)
    origin = contact_pts.mean(axis=0)
    vessel_s = (vessel_pts - origin) @ vessel_axis
    contact_s = (contact_pts - origin) @ vessel_axis
    lower = float(contact_s.min() - min_offset_mm)
    upper = float(contact_s.max() + min_offset_mm)

    reference = np.zeros_like(vessel, dtype=bool)
    reference_coords = vessel_coords[(vessel_s <= lower) | (vessel_s >= upper)]
    reference[tuple(reference_coords.T)] = True
    return reference


def _slice_component_metrics(
    component_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
) -> dict[str, float]:
    sx, sy, _ = spacing_xyz_mm
    coords = np.argwhere(component_mask)
    if coords.shape[0] == 0:
        return {
            "area_mm2": 0.0,
            "major_mm": 0.0,
            "minor_mm": 0.0,
            "axis_ratio": 1.0,
            "circularity": 1.0,
            "solidity": 1.0,
        }
    pts = coords.astype(np.float64) * np.asarray([sy, sx], dtype=np.float64)
    center = pts.mean(axis=0)
    centered = pts - center
    if pts.shape[0] >= 2:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ vh.T
        stds = proj.std(axis=0)
        major = float(max(4.0 * stds[0], sx))
        minor = float(max(4.0 * stds[1] if stds.shape[0] > 1 else sx, min(sx, sy)))
    else:
        major = sx
        minor = min(sx, sy)
    if major < minor:
        major, minor = minor, major
    axis_ratio = float(minor / major) if major > 0 else 1.0
    area_mm2 = float(coords.shape[0]) * sx * sy

    perim = 0.0
    perim += float(np.count_nonzero(component_mask & ~np.pad(component_mask[1:, :], ((0, 1), (0, 0))))) * sx
    perim += float(np.count_nonzero(component_mask & ~np.pad(component_mask[:-1, :], ((1, 0), (0, 0))))) * sx
    perim += float(np.count_nonzero(component_mask & ~np.pad(component_mask[:, 1:], ((0, 0), (0, 1))))) * sy
    perim += float(np.count_nonzero(component_mask & ~np.pad(component_mask[:, :-1], ((0, 0), (1, 0))))) * sy
    circularity = float(4.0 * math.pi * area_mm2 / (perim**2)) if perim > 0 else 1.0

    offsets = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    corners = (coords[:, None, :].astype(np.float64) + offsets[None, :, :]).reshape(-1, 2)
    corners *= np.asarray([sy, sx], dtype=np.float64)
    corners = np.unique(corners, axis=0)
    solidity = 1.0
    if corners.shape[0] >= 3:
        try:
            hull = ConvexHull(corners)
            hull_area = float(hull.volume)
            if hull_area > 0:
                solidity = float(area_mm2 / hull_area)
        except QhullError:
            solidity = 1.0
    return {
        "area_mm2": area_mm2,
        "major_mm": major,
        "minor_mm": minor,
        "axis_ratio": axis_ratio,
        "circularity": circularity,
        "solidity": solidity,
    }


def _contact_zone_wall_irregularity_sd_mm(
    component_mask: np.ndarray,
    tumor_near_mask: np.ndarray,
    spacing_xy_mm: tuple[float, float],
    angle_step_deg: float = WALL_IRREGULARITY_ANGLE_STEP_DEG,
) -> float:
    if not np.any(component_mask):
        return 0.0
    boundary = component_mask & ~binary_erosion(
        component_mask,
        structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool),
        border_value=0,
    )
    contact_boundary = boundary & tumor_near_mask
    if np.count_nonzero(contact_boundary) < 3:
        return 0.0

    sx, sy = spacing_xy_mm
    component_pts = np.argwhere(component_mask).astype(np.float64) * np.asarray([sy, sx], dtype=np.float64)
    boundary_pts = np.argwhere(contact_boundary).astype(np.float64) * np.asarray([sy, sx], dtype=np.float64)
    center = component_pts.mean(axis=0)
    vectors = boundary_pts - center
    radii = np.linalg.norm(vectors, axis=1)
    valid = radii > 0
    if np.count_nonzero(valid) < 3:
        return 0.0
    vectors = vectors[valid]
    radii = radii[valid]
    angles = (np.degrees(np.arctan2(vectors[:, 0], vectors[:, 1])) + 360.0) % 360.0
    bin_count = int(round(360.0 / angle_step_deg))
    if bin_count <= 0:
        return 0.0

    binned_radii: list[float] = []
    bin_ids = np.floor(angles / angle_step_deg).astype(int)
    bin_ids = np.clip(bin_ids, 0, bin_count - 1)
    for bin_id in range(bin_count):
        values = radii[bin_ids == bin_id]
        if values.size:
            binned_radii.append(float(np.median(values)))
    if len(binned_radii) < 3:
        return 0.0

    sampled = np.asarray(binned_radii, dtype=np.float64)
    return float(np.std(sampled))


def _local_slice_metrics(
    vessel: np.ndarray,
    local_mask: np.ndarray,
    distance_to_tumor_mm: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    contact_tolerance_mm: float = 1.5,
) -> dict[str, float]:
    min_axis_ratio = 1.0
    min_circularity = 1.0
    min_solidity = 1.0
    min_minor_mm = float("inf")
    total_contact_perim = 0.0
    total_perim = 0.0
    max_wall_irregularity_sd_mm = 0.0

    for z in np.unique(np.argwhere(local_mask)[:, 0]):
        slice_vessel = vessel[z]
        if not np.any(slice_vessel):
            continue
        lab, num = label(slice_vessel, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8))
        if num == 0:
            continue
        best_label = None
        best_dist = float("inf")
        for idx in range(1, num + 1):
            comp = lab == idx
            d = float(distance_to_tumor_mm[z][comp].min())
            if d < best_dist:
                best_dist = d
                best_label = idx
        if best_label is None:
            continue
        comp = lab == best_label
        metrics = _slice_component_metrics(comp, spacing_xyz_mm)
        min_axis_ratio = min(min_axis_ratio, metrics["axis_ratio"])
        min_circularity = min(min_circularity, metrics["circularity"])
        min_solidity = min(min_solidity, metrics["solidity"])
        min_minor_mm = min(min_minor_mm, metrics["minor_mm"])

        sx, sy, _ = spacing_xyz_mm
        tumor_near = distance_to_tumor_mm[z] <= contact_tolerance_mm
        max_wall_irregularity_sd_mm = max(
            max_wall_irregularity_sd_mm,
            _contact_zone_wall_irregularity_sd_mm(comp, tumor_near, (sx, sy)),
        )
        perim = 0.0
        contact = 0.0
        top = comp & ~np.pad(comp[1:, :], ((0, 1), (0, 0)))
        bottom = comp & ~np.pad(comp[:-1, :], ((1, 0), (0, 0)))
        left = comp & ~np.pad(comp[:, 1:], ((0, 0), (0, 1)))
        right = comp & ~np.pad(comp[:, :-1], ((0, 0), (1, 0)))
        perim += float(np.count_nonzero(top | bottom)) * sx
        perim += float(np.count_nonzero(left | right)) * sy
        contact += float(np.count_nonzero(top & np.pad(tumor_near[1:, :], ((0, 1), (0, 0))))) * sx
        contact += float(np.count_nonzero(bottom & np.pad(tumor_near[:-1, :], ((1, 0), (0, 0))))) * sx
        contact += float(np.count_nonzero(left & np.pad(tumor_near[:, 1:], ((0, 0), (0, 1))))) * sy
        contact += float(np.count_nonzero(right & np.pad(tumor_near[:, :-1], ((0, 0), (1, 0))))) * sy
        total_perim += perim
        total_contact_perim += contact

    angle_deg = 0.0
    if total_perim > 0:
        angle_deg = min(360.0, 360.0 * total_contact_perim / total_perim)
    return {
        "min_axis_ratio": min_axis_ratio,
        "min_circularity": min_circularity,
        "min_solidity": min_solidity,
        "min_minor_mm": 0.0 if min_minor_mm == float("inf") else min_minor_mm,
        "circumferential_contact_angle_deg": angle_deg,
        "max_wall_irregularity_sd_mm": max_wall_irregularity_sd_mm,
    }


def _reference_diameter_mm(vessel: np.ndarray, reference_mask: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> float:
    if not np.any(reference_mask):
        return float("nan")
    dist_inside = distance_transform_edt(vessel, sampling=_spacing_xyz_to_zyx(spacing_xyz_mm))
    radii = dist_inside[reference_mask]
    if radii.size == 0:
        return float("nan")
    return float(2.0 * np.median(radii))


def _local_min_diameter_mm(vessel: np.ndarray, local_mask: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> float:
    if not np.any(local_mask):
        return float("nan")
    dist_inside = distance_transform_edt(vessel, sampling=_spacing_xyz_to_zyx(spacing_xyz_mm))
    radii = dist_inside[local_mask]
    if radii.size == 0:
        return float("nan")
    return float(2.0 * radii.min())


def _contact_pattern(local_components: int, total_length_mm: float) -> str:
    if local_components <= 0:
        return "none"
    if local_components > 1:
        return "multifocal"
    if total_length_mm <= 3.0:
        return "focal"
    if total_length_mm <= 10.0:
        return "patchy"
    return "long_segment"


def _derive_smpv_confluence_mask(
    pv_mask: np.ndarray | None,
    smv_mask: np.ndarray | None,
    spacing_xyz_mm: tuple[float, float, float],
) -> np.ndarray | None:
    pv = _as_bool(pv_mask)
    smv = _as_bool(smv_mask)
    if pv is None or smv is None or not np.any(pv) or not np.any(smv):
        return None

    spacing_zyx = _spacing_xyz_to_zyx(spacing_xyz_mm)
    distance_to_smv = distance_transform_edt(~smv, sampling=spacing_zyx)
    distance_to_pv = distance_transform_edt(~pv, sampling=spacing_zyx)

    near_thresholds_mm = (3.0, 6.0, 10.0)
    confluence_mask = None
    for threshold_mm in near_thresholds_mm:
        pv_near = pv & (distance_to_smv <= threshold_mm)
        smv_near = smv & (distance_to_pv <= threshold_mm)
        candidate = pv_near | smv_near
        if np.any(candidate):
            confluence_mask = candidate
            break

    if confluence_mask is None or not np.any(confluence_mask):
        return None

    lab, num = label(confluence_mask, structure=generate_binary_structure(3, 2))
    if num <= 1:
        return confluence_mask

    pv_touch = pv & confluence_mask
    smv_touch = smv & confluence_mask
    best_label = None
    best_score = -1
    for idx in range(1, num + 1):
        comp = lab == idx
        score = int(np.count_nonzero(comp & pv_touch)) + int(np.count_nonzero(comp & smv_touch))
        if score > best_score:
            best_score = score
            best_label = idx
    if best_label is None:
        return confluence_mask
    return lab == best_label


def _derive_deformation_type(
    narrowing_ratio_pct: float,
    min_axis_ratio: float,
    min_circularity: float,
    max_indentation_depth_ratio: float,
    teardrop_flag: int,
    kink_angle_deg: float,
    vessel_occlusion: int,
) -> str:
    types: list[str] = []
    if max_indentation_depth_ratio >= 0.10:
        types.append("indentation")
    if min_axis_ratio < 0.65:
        types.append("flattening")
    if teardrop_flag >= 1:
        types.append("teardrop")
    if narrowing_ratio_pct >= 20:
        types.append("eccentric_narrowing")
    if min_circularity < 0.75:
        types.append("wall_irregularity")
    if kink_angle_deg >= 20:
        types.append("angulation_or_tethering")
    if vessel_occlusion == 1:
        types.append("segmental_collapse")
        types.append("occlusion")
    return ";".join(types)


def _derive_deformation_grade(
    assessable: int,
    vessel_occlusion: int,
    diameter_loss_ratio: float,
    axis_distortion_ratio: float,
    indentation_depth_ratio: float,
    kink_angle_deg: float,
    teardrop_flag: int,
    wall_irregularity_ratio: float,
    deformation_length_mm: float,
    uncertainty_reason: str,
) -> int | float:
    def safe_value(value: float) -> float:
        return 0.0 if math.isnan(value) else float(value)

    diameter_loss_ratio = safe_value(diameter_loss_ratio)
    axis_distortion_ratio = safe_value(axis_distortion_ratio)
    indentation_depth_ratio = safe_value(indentation_depth_ratio)
    kink_angle_deg = safe_value(kink_angle_deg)
    wall_irregularity_ratio = safe_value(wall_irregularity_ratio)
    deformation_length_mm = safe_value(deformation_length_mm)

    teardrop_eccentricity = 0.80 if teardrop_flag >= 2 else 0.65 if teardrop_flag >= 1 else 0.0
    measurement = PaperVDGMeasurement(
        diameter_loss_ratio=diameter_loss_ratio,
        axis_distortion_ratio=axis_distortion_ratio,
        indentation_depth_ratio=indentation_depth_ratio,
        kink_angle_deg=kink_angle_deg,
        teardrop_eccentricity=teardrop_eccentricity,
        teardrop_tumor_facing_concavity=teardrop_flag >= 1,
        teardrop_slitlike_tumor_facing_concavity=teardrop_flag >= 2,
        wall_irregularity_ratio=wall_irregularity_ratio,
        near_occlusion=vessel_occlusion == 1,
        deformation_length_mm=deformation_length_mm,
        assessable=assessable != 0,
        minimal_contour_irregularity_or_uncertainty=bool(uncertainty_reason),
    )
    return derive_paper_vdg_grade(measurement)


def extract_single_vessel_deformation_features(
    tumor_mask: np.ndarray,
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    vessel_name: str,
    config: VesselDeformationConfig | None = None,
    progress_logger: Callable[[str], None] | None = None,
) -> dict[str, float | int | str]:
    cfg = config or VesselDeformationConfig()
    result = _empty_result(vessel_name)
    vessel_t0 = time.perf_counter()
    if progress_logger is not None:
        progress_logger(f"start vessel={vessel_name}")
    tumor = _as_bool(tumor_mask)
    vessel = _as_bool(vessel_mask)

    if tumor is None or vessel is None:
        return _mark_not_assessable(result, "missing_mask")
    if tumor.shape != vessel.shape:
        return _mark_not_assessable(result, "shape_mismatch")
    if not np.any(vessel):
        return _mark_not_assessable(result, "empty_vessel_mask")
    if not np.any(tumor):
        return _mark_not_assessable(result, "empty_tumor_mask")

    surface_geometry = _surface_contact_geometry(
        tumor,
        vessel,
        spacing_xyz_mm,
        contact_tolerance_mm=cfg.contact_tolerance_mm,
        near_contact_threshold_mm=cfg.near_contact_threshold_mm,
    )
    raw_min_distance_mm = float(surface_geometry["raw_min_distance_mm"])
    min_distance_mm = float(surface_geometry["min_distance_mm"])
    contact_mask = np.asarray(surface_geometry["contact_mask"], dtype=bool)
    local_mask = np.asarray(surface_geometry["near_mask"], dtype=bool)
    distance_to_tumor = distance_transform_edt(~tumor, sampling=_spacing_xyz_to_zyx(spacing_xyz_mm))
    reference_source_mask = contact_mask if np.any(contact_mask) else local_mask
    reference_mask = _reference_segment_mask(
        vessel,
        reference_source_mask,
        spacing_xyz_mm,
        min_offset_mm=cfg.reference_offset_mm,
    )

    result["raw_min_distance_mm"] = raw_min_distance_mm
    result["min_distance_mm"] = min_distance_mm
    result["vessel_segment_involved"] = "NA"
    result["interface_plane_count"] = int(np.unique(np.argwhere(contact_mask)[:, 0]).size) if np.any(contact_mask) else 0
    result["axial_contact_length_mm"] = float(result["interface_plane_count"]) * spacing_xyz_mm[2]

    local_components = 0
    total_contact_length_mm = 0.0
    if np.any(local_mask):
        lab, local_components = label(local_mask, structure=generate_binary_structure(3, 2))
        for idx in range(1, local_components + 1):
            comp_coords = np.argwhere(lab == idx)
            total_contact_length_mm += _projection_length_mm(comp_coords, spacing_xyz_mm)
    result["total_contact_length_mm"] = total_contact_length_mm
    result["deformation_length_mm"] = total_contact_length_mm
    result["contact_pattern"] = _contact_pattern(local_components, total_contact_length_mm)

    if progress_logger is not None:
        progress_logger(f"centerline_start vessel={vessel_name}")
    centerline_t0 = time.perf_counter()
    centerline_metrics = compute_centerline_orthogonal_contact_metrics(
        tumor_mask=tumor,
        vessel_mask=vessel,
        spacing_xyz_mm=spacing_xyz_mm,
        config=CenterlineContactConfig(
            contact_tolerance_mm=cfg.contact_tolerance_mm,
            near_contact_tolerance_mm=cfg.near_contact_threshold_mm,
        ),
    )
    if progress_logger is not None:
        progress_logger(
            f"centerline_done vessel={vessel_name} seconds={time.perf_counter() - centerline_t0:.3f} "
            f"available={centerline_metrics.get('centerline_available_flag', 0)}"
        )
    for key in [
        "centerline_available_flag",
        "centerline_length_mm",
        "centerline_component_count",
        "centerline_component_used_count",
        "centerline_sample_step_mm",
        "orthogonal_plane_spacing_mm",
        "orthogonal_plane_radius_mm",
        "valid_orthogonal_plane_count",
        "contact_plane_count_centerline",
        "max_angle_centerline_s_mm",
        "contact_focus_count",
        "total_contact_angle_deg",
        "contact_angle_focus_count",
        "contact_gap_merge_mm",
        "near_contact_angle_deg",
        "near_contact_axial_length_mm",
        "near_contact_total_length_mm",
        "angle_measurement_method",
        "length_measurement_method",
        "centerline_error_message",
    ]:
        result[key] = centerline_metrics.get(key, result.get(key))
    if centerline_metrics["centerline_available_flag"] == 1:
        result["circumferential_contact_angle_deg"] = float(centerline_metrics["circumferential_contact_angle_deg"])
        result["axial_contact_length_mm"] = float(centerline_metrics["axial_contact_length_mm"])
        result["total_contact_length_mm"] = float(centerline_metrics["total_contact_length_mm"])
        result["deformation_length_mm"] = float(centerline_metrics["total_contact_length_mm"])
        result["contact_pattern"] = _contact_pattern(
            int(centerline_metrics["contact_focus_count"]),
            float(centerline_metrics["total_contact_length_mm"]),
        )
        result["measurement_method"] = "centerline_contact_v2_proxy_deformation_components"

    surface_length_metrics = _project_faces_to_centerline_lengths(
        vessel,
        spacing_xyz_mm,
        np.asarray(surface_geometry["vessel_verts_mm"], dtype=np.float64),
        np.asarray(surface_geometry["vessel_faces"], dtype=np.int64),
        np.asarray(surface_geometry["contact_face_indices"], dtype=np.int64),
        sample_step_mm=1.0,
    )
    if int(surface_length_metrics["contact_focus_count"]) > 0:
        result["axial_contact_length_mm"] = float(surface_length_metrics["axial_contact_length_mm"])
        result["total_contact_length_mm"] = float(surface_length_metrics["total_contact_length_mm"])
        result["deformation_length_mm"] = float(surface_length_metrics["total_contact_length_mm"])
        result["contact_focus_count"] = int(surface_length_metrics["contact_focus_count"])
        result["length_measurement_method"] = str(surface_length_metrics["length_measurement_method"])
        result["contact_pattern"] = _contact_pattern(
            int(surface_length_metrics["contact_focus_count"]),
            float(surface_length_metrics["total_contact_length_mm"]),
        )

    centerline_deformation = compute_centerline_orthogonal_deformation_metrics(
        tumor_mask=tumor,
        vessel_mask=vessel,
        spacing_xyz_mm=spacing_xyz_mm,
        config=CenterlineDeformationConfig(
            contact_tolerance_mm=cfg.contact_tolerance_mm,
            near_contact_tolerance_mm=cfg.near_contact_threshold_mm,
            reference_offset_mm=cfg.reference_offset_mm,
        ),
    )
    for key in [
        "valid_deformation_plane_count",
        "reference_diameter_mm",
        "local_min_diameter_mm",
        "teardrop_eccentricity",
        "teardrop_tumor_facing_concavity",
        "teardrop_slitlike_tumor_facing_concavity",
        "centerline_deformation_error_message",
    ]:
        result[key] = centerline_deformation.get(key, result.get(key))
    has_centerline_deformation = centerline_deformation.get("deformation_measurement_method") == "centerline_orthogonal_deformation"

    if progress_logger is not None:
        progress_logger(f"surface_start vessel={vessel_name}")
    surface_t0 = time.perf_counter()
    contact_surface_area_mm2 = float(surface_geometry["contact_surface_area_mm2"])
    result["contact_surface_area_mm2"] = contact_surface_area_mm2
    local_surface_mask = _local_surface_segment_mask(
        vessel,
        contact_mask,
        spacing_xyz_mm,
        extension_mm=cfg.surface_segment_extension_mm,
    )
    try:
        vessel_surface_area_mm2 = _surface_area_mm2(local_surface_mask, spacing_xyz_mm)
    except Exception:
        vessel_surface_area_mm2 = float("nan")
    if progress_logger is not None:
        progress_logger(
            f"surface_done vessel={vessel_name} seconds={time.perf_counter() - surface_t0:.3f} "
            f"contact_area_mm2={contact_surface_area_mm2:.3f}"
        )
    result["vessel_surface_involved_ratio_pct"] = (
        float(100.0 * contact_surface_area_mm2 / vessel_surface_area_mm2)
        if vessel_surface_area_mm2 and not math.isnan(vessel_surface_area_mm2) and vessel_surface_area_mm2 > 0
        else float("nan")
    )

    fallback_local_metrics = _local_slice_metrics(
        vessel,
        local_mask,
        distance_to_tumor,
        spacing_xyz_mm,
        contact_tolerance_mm=cfg.contact_tolerance_mm,
    ) if np.any(local_mask) else {
        "min_axis_ratio": float("nan"),
        "min_circularity": float("nan"),
        "min_solidity": float("nan"),
        "min_minor_mm": float("nan"),
        "circumferential_contact_angle_deg": 0.0,
        "max_wall_irregularity_sd_mm": 0.0,
    }
    if has_centerline_deformation:
        local_metrics = {
            "min_axis_ratio": float(centerline_deformation["min_axis_ratio"]),
            "min_circularity": float(centerline_deformation["min_circularity"]),
            "min_solidity": float(centerline_deformation["min_solidity"]),
            "min_minor_mm": float(centerline_deformation["min_minor_mm"]),
            "circumferential_contact_angle_deg": fallback_local_metrics["circumferential_contact_angle_deg"],
            "max_wall_irregularity_sd_mm": float(centerline_deformation["max_wall_irregularity_sd_mm"]),
        }
        result["measurement_method"] = "centerline_orthogonal_deformation_v1"
    else:
        local_metrics = fallback_local_metrics
    result["min_axis_ratio"] = local_metrics["min_axis_ratio"]
    result["min_circularity"] = local_metrics["min_circularity"]
    if result["centerline_available_flag"] != 1:
        result["circumferential_contact_angle_deg"] = local_metrics["circumferential_contact_angle_deg"]

    if has_centerline_deformation:
        ref_diameter_mm = float(centerline_deformation["reference_diameter_mm"])
        local_min_diameter_mm = float(centerline_deformation["local_min_diameter_mm"])
        diameter_loss_ratio = float(centerline_deformation["diameter_loss_ratio"])
        max_diameter_loss_pct = 100.0 * diameter_loss_ratio if not math.isnan(diameter_loss_ratio) else float("nan")
        max_indentation_depth_ratio = float(centerline_deformation["indentation_depth_ratio"])
        local_area = math.pi * (local_min_diameter_mm / 2.0) ** 2 if not math.isnan(local_min_diameter_mm) else float("nan")
        ref_area = math.pi * (ref_diameter_mm / 2.0) ** 2 if not math.isnan(ref_diameter_mm) else float("nan")
        max_lumen_area_loss_pct = max(0.0, 100.0 * (1.0 - local_area / ref_area)) if ref_area and not math.isnan(ref_area) and ref_area > 0 else float("nan")
    else:
        ref_diameter_mm = _reference_diameter_mm(vessel, reference_mask, spacing_xyz_mm)
        local_min_diameter_mm = _local_min_diameter_mm(vessel, local_mask, spacing_xyz_mm)
        if not math.isnan(ref_diameter_mm) and ref_diameter_mm > 0 and not math.isnan(local_min_diameter_mm):
            max_diameter_loss_pct = max(0.0, 100.0 * (1.0 - local_min_diameter_mm / ref_diameter_mm))
            local_area = math.pi * (local_min_diameter_mm / 2.0) ** 2
            ref_area = math.pi * (ref_diameter_mm / 2.0) ** 2
            max_lumen_area_loss_pct = max(0.0, 100.0 * (1.0 - local_area / ref_area)) if ref_area > 0 else float("nan")
            max_indentation_depth_ratio = max(0.0, (ref_diameter_mm - local_metrics["min_minor_mm"]) / ref_diameter_mm) if not math.isnan(local_metrics["min_minor_mm"]) else float("nan")
        else:
            max_diameter_loss_pct = float("nan")
            max_lumen_area_loss_pct = float("nan")
            max_indentation_depth_ratio = float("nan")
        diameter_loss_ratio = max_diameter_loss_pct / 100.0 if not math.isnan(max_diameter_loss_pct) else float("nan")
    result["max_diameter_loss_pct"] = max_diameter_loss_pct
    result["vessel_narrowing_ratio_pct"] = max_diameter_loss_pct
    result["max_lumen_area_loss_pct"] = max_lumen_area_loss_pct
    result["max_indentation_depth_ratio"] = max_indentation_depth_ratio
    result["reference_diameter_mm"] = ref_diameter_mm
    result["local_min_diameter_mm"] = local_min_diameter_mm

    if has_centerline_deformation:
        centerline_displacement_mm = float(centerline_deformation["axis_distortion_ratio"]) * ref_diameter_mm
        kink_angle_deg = float(centerline_deformation["kink_angle_deg"])
    elif np.any(reference_mask):
        ref_center, ref_axis = _principal_axis(np.argwhere(reference_mask), spacing_xyz_mm)
        if np.any(local_mask):
            _, local_axis = _principal_axis(np.argwhere(local_mask), spacing_xyz_mm)
            centerline_displacement_mm = _point_line_max_distance_mm(np.argwhere(local_mask), ref_center, ref_axis, spacing_xyz_mm)
            kink_angle_deg = _angle_between_axes_deg(ref_axis, local_axis)
        else:
            centerline_displacement_mm = float("nan")
            kink_angle_deg = float("nan")
    else:
        ref_center, ref_axis = _principal_axis(np.argwhere(vessel), spacing_xyz_mm)
        if np.any(local_mask):
            _, local_axis = _principal_axis(np.argwhere(local_mask), spacing_xyz_mm)
            centerline_displacement_mm = _point_line_max_distance_mm(np.argwhere(local_mask), ref_center, ref_axis, spacing_xyz_mm)
            kink_angle_deg = _angle_between_axes_deg(ref_axis, local_axis)
        else:
            centerline_displacement_mm = float("nan")
            kink_angle_deg = float("nan")
    result["centerline_displacement_mm"] = centerline_displacement_mm
    result["kink_angle_deg"] = kink_angle_deg
    axis_distortion_ratio = (
        centerline_displacement_mm / ref_diameter_mm
        if not math.isnan(centerline_displacement_mm) and not math.isnan(ref_diameter_mm) and ref_diameter_mm > 0
        else float("nan")
    )
    if has_centerline_deformation:
        axis_distortion_ratio = float(centerline_deformation["axis_distortion_ratio"])
        wall_irregularity_ratio = float(centerline_deformation["wall_irregularity_ratio"])
    else:
        wall_irregularity_ratio = (
            float(local_metrics["max_wall_irregularity_sd_mm"]) / ref_diameter_mm
            if not math.isnan(ref_diameter_mm) and ref_diameter_mm > 0
            else float("nan")
        )
    result["wall_irregularity_ratio"] = wall_irregularity_ratio

    teardrop_quantitative_flag = int(centerline_deformation["teardrop_quantitative_flag"]) if has_centerline_deformation else 0
    if (not has_centerline_deformation) and (
        vessel_name in TEARDROP_PRIORITY_VESSELS
        and not math.isnan(max_indentation_depth_ratio)
        and max_indentation_depth_ratio >= 0.10
        and not math.isnan(result["min_axis_ratio"])
        and not math.isnan(result["min_circularity"])
    ):
        axis_ratio = max(0.0, min(1.0, float(result["min_axis_ratio"])))
        eccentricity = math.sqrt(max(0.0, 1.0 - axis_ratio**2))
        single_concavity_proxy = (
            float(result["min_circularity"]) < 0.75
            or float(local_metrics["min_solidity"]) < 0.90
        )
        slitlike_concavity_proxy = (
            float(result["min_circularity"]) < 0.60
            or float(local_metrics["min_solidity"]) < 0.80
        )
        if eccentricity >= 0.80 and slitlike_concavity_proxy:
            teardrop_quantitative_flag = 2
        elif eccentricity >= 0.65 and single_concavity_proxy:
            teardrop_quantitative_flag = 1
    result["teardrop_quantitative_flag"] = teardrop_quantitative_flag
    result["teardrop_deformity"] = teardrop_quantitative_flag

    near_field = raw_min_distance_mm <= cfg.near_contact_threshold_mm
    if not near_field:
        result["deformation_assessable"] = 1
        result["deformation_grade"] = 0
        result["deformation_type"] = ""
        result["deformation_contact_coupling"] = 0
        result["deformation_length_mm"] = 0.0
        result["vessel_contact_status"] = 0
        result["vessel_deformity"] = 0
        result["vessel_narrowing"] = 0
        result["vessel_occlusion"] = 0
        result["legacy_wall_irregularity_binary_flag"] = 0
        result["teardrop_deformity"] = 0
        result["teardrop_quantitative_flag"] = 0
        result["branch_or_confluence_deformation"] = 0
        result["deformation_reconstructability_impact"] = 0
        result["vessel_reconstructable"] = 0
        result["reconstructability_basis"] = ""
        result["deformation_confidence"] = 3
        result["uncertainty_reason"] = ""
        if progress_logger is not None:
            progress_logger(f"done vessel={vessel_name} seconds={time.perf_counter() - vessel_t0:.3f}")
        return result

    uncertainty_reasons: list[str] = []
    assessable = 1
    if np.count_nonzero(reference_mask) < cfg.min_reference_voxels:
        assessable = 0
        uncertainty_reasons.append("reference_segment_insufficient")
    if np.count_nonzero(local_mask) < cfg.min_local_voxels:
        uncertainty_reasons.append("local_segment_small")
    if math.isnan(max_diameter_loss_pct):
        uncertainty_reasons.append("diameter_ratio_unavailable")
    result["deformation_assessable"] = assessable

    if raw_min_distance_mm > cfg.near_contact_threshold_mm:
        deformation_contact_coupling = 0
    elif raw_min_distance_mm > cfg.contact_tolerance_mm:
        deformation_contact_coupling = 1
    elif result["circumferential_contact_angle_deg"] > 180 or contact_surface_area_mm2 > 0:
        deformation_contact_coupling = 2
        if result["circumferential_contact_angle_deg"] > 180:
            deformation_contact_coupling = 3
    else:
        deformation_contact_coupling = 2
    result["deformation_contact_coupling"] = deformation_contact_coupling

    vessel_narrowing = int(not math.isnan(max_diameter_loss_pct) and max_diameter_loss_pct >= 20.0)
    vessel_occlusion = int(not math.isnan(max_diameter_loss_pct) and max_diameter_loss_pct >= 95.0)
    legacy_wall_irregularity_binary_flag = int(
        not math.isnan(wall_irregularity_ratio) and wall_irregularity_ratio >= VDG3_WALL_IRREGULARITY_RATIO
    )
    vessel_deformity = int(
        vessel_narrowing
        or legacy_wall_irregularity_binary_flag
        or teardrop_quantitative_flag >= 1
        or (not math.isnan(result["min_axis_ratio"]) and result["min_axis_ratio"] < 0.8)
        or (not math.isnan(kink_angle_deg) and kink_angle_deg >= 20)
    )
    result["vessel_narrowing"] = vessel_narrowing
    result["vessel_occlusion"] = vessel_occlusion
    result["legacy_wall_irregularity_binary_flag"] = legacy_wall_irregularity_binary_flag
    result["vessel_deformity"] = vessel_deformity

    result["deformation_type"] = _derive_deformation_type(
        max_diameter_loss_pct if not math.isnan(max_diameter_loss_pct) else 0.0,
        result["min_axis_ratio"] if not math.isnan(result["min_axis_ratio"]) else 1.0,
        result["min_circularity"] if not math.isnan(result["min_circularity"]) else 1.0,
        max_indentation_depth_ratio if not math.isnan(max_indentation_depth_ratio) else 0.0,
        teardrop_quantitative_flag,
        kink_angle_deg if not math.isnan(kink_angle_deg) else 0.0,
        vessel_occlusion,
    )

    result["deformation_grade"] = _derive_deformation_grade(
        assessable,
        vessel_occlusion,
        diameter_loss_ratio,
        axis_distortion_ratio,
        max_indentation_depth_ratio,
        kink_angle_deg,
        teardrop_quantitative_flag,
        wall_irregularity_ratio,
        float(result["deformation_length_mm"]) if not math.isnan(result["deformation_length_mm"]) else 0.0,
        ";".join(uncertainty_reasons),
    )

    if raw_min_distance_mm > cfg.near_contact_threshold_mm:
        result["vessel_contact_status"] = 0
    elif raw_min_distance_mm > cfg.contact_tolerance_mm:
        result["vessel_contact_status"] = 1
    else:
        result["vessel_contact_status"] = 2

    grade_value = float(result["deformation_grade"])
    if assessable == 0 or grade_value == 9:
        result["branch_or_confluence_deformation"] = 0
        result["deformation_reconstructability_impact"] = float("nan")
        result["vessel_reconstructable"] = float("nan")
        result["reconstructability_basis"] = "not_assessable"
    else:
        contact_focus_count = int(result["contact_focus_count"]) if not math.isnan(result["contact_focus_count"]) else local_components
        result["branch_or_confluence_deformation"] = int(
            vessel_name in SPECIAL_CONFLUENCE_VESSELS and (contact_focus_count > 1 or grade_value >= 3)
        )
        result["deformation_reconstructability_impact"] = (
            3 if grade_value >= 4 else 2 if grade_value >= 3 else 1 if grade_value >= 2 else 0
        )
        if result["vessel_contact_status"] in {0, 1}:
            result["vessel_reconstructable"] = 0
        else:
            result["vessel_reconstructable"] = (
                3 if result["deformation_reconstructability_impact"] >= 3
                else 2 if result["deformation_reconstructability_impact"] == 2
                else 1
            )
        if result["deformation_reconstructability_impact"] >= 2:
            result["reconstructability_basis"] = "high_grade_deformation_or_multifocal_confluence_involvement"
        elif result["deformation_reconstructability_impact"] == 1:
            result["reconstructability_basis"] = "mild_deformation_with_preserved_reference_segment"
        else:
            result["reconstructability_basis"] = ""

    if assessable == 0:
        result["deformation_confidence"] = 1
    elif uncertainty_reasons:
        result["deformation_confidence"] = 2
    else:
        result["deformation_confidence"] = 3
    result["uncertainty_reason"] = ";".join(uncertainty_reasons)

    if progress_logger is not None:
        progress_logger(f"done vessel={vessel_name} seconds={time.perf_counter() - vessel_t0:.3f}")
    return result


def extract_vessel_rows_from_multilabel_mask(
    tumor_mask: np.ndarray,
    vessel_multilabel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    smv_mask: np.ndarray | None = None,
    config: VesselDeformationConfig | None = None,
    progress_logger: Callable[[str], None] | None = None,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for label_value, vessel_name in VESSEL_LABEL_MAP.items():
        vessel_mask = vessel_multilabel_mask == label_value
        row = extract_single_vessel_deformation_features(
            tumor_mask=tumor_mask,
            vessel_mask=vessel_mask,
            spacing_xyz_mm=spacing_xyz_mm,
            vessel_name=vessel_name,
            config=config,
            progress_logger=progress_logger,
        )
        rows.append(row)

    if smv_mask is not None:
        row = extract_single_vessel_deformation_features(
            tumor_mask=tumor_mask,
            vessel_mask=smv_mask,
            spacing_xyz_mm=spacing_xyz_mm,
            vessel_name="SMV",
            config=config,
            progress_logger=progress_logger,
        )
        rows.append(row)

        confluence_mask = _derive_smpv_confluence_mask(
            pv_mask=(vessel_multilabel_mask == 2),
            smv_mask=smv_mask,
            spacing_xyz_mm=spacing_xyz_mm,
        )
        if confluence_mask is not None:
            row = extract_single_vessel_deformation_features(
                tumor_mask=tumor_mask,
                vessel_mask=confluence_mask,
                spacing_xyz_mm=spacing_xyz_mm,
                vessel_name="SMPV_confluence",
                config=config,
                progress_logger=progress_logger,
            )
        else:
            row = _empty_result("SMPV_confluence")
            row["deformation_assessable"] = 0
            row["uncertainty_reason"] = "smpv_confluence_unavailable"
            row["error_message"] = "smpv_confluence_unavailable"
        rows.append(row)
    else:
        smv_row = _empty_result("SMV")
        smv_row["deformation_assessable"] = 0
        smv_row["uncertainty_reason"] = "missing_smv_mask"
        smv_row["error_message"] = "missing_smv_mask"
        rows.append(smv_row)

        confluence_row = _empty_result("SMPV_confluence")
        confluence_row["deformation_assessable"] = 0
        confluence_row["uncertainty_reason"] = "smpv_confluence_unavailable_missing_smv_mask"
        confluence_row["error_message"] = "smpv_confluence_unavailable_missing_smv_mask"
        rows.append(confluence_row)
    return rows
