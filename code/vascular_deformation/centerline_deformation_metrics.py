from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import ConvexHull, QhullError

from centerline_contact_metrics import (
    _contact_angle_on_plane,
    _sample_plane,
    _tangent,
    extract_centerline_points,
)


@dataclass(frozen=True)
class CenterlineDeformationConfig:
    centerline_sample_step_mm: float = 1.0
    orthogonal_plane_spacing_mm: float = 0.5
    orthogonal_plane_radius_mm: float = 12.0
    contact_tolerance_mm: float = 1.5
    near_contact_tolerance_mm: float = 3.0
    reference_offset_mm: float = 20.0
    contact_angle_bin_deg: float = 5.0
    contact_angle_gap_merge_deg: float = 10.0
    tumor_facing_angle_tolerance_deg: float = 30.0
    wall_angle_step_deg: float = 10.0
    min_valid_plane_count: int = 5


def _component_boundary(mask: np.ndarray) -> np.ndarray:
    return mask & ~binary_erosion(
        mask,
        structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool),
        border_value=0,
    )


def _angle_difference_deg(a: np.ndarray | float, b: float) -> np.ndarray | float:
    return np.abs(((np.asarray(a) - b + 180.0) % 360.0) - 180.0)


def _perimeter_2d(mask: np.ndarray, plane_spacing_mm: float) -> float:
    top = mask & ~np.pad(mask[1:, :], ((0, 1), (0, 0)))
    bottom = mask & ~np.pad(mask[:-1, :], ((1, 0), (0, 0)))
    left = mask & ~np.pad(mask[:, 1:], ((0, 0), (0, 1)))
    right = mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0)))
    return float(np.count_nonzero(top | bottom | left | right)) * plane_spacing_mm


def _solidity_2d(mask: np.ndarray) -> float:
    coords = np.argwhere(mask)
    if coords.shape[0] < 3:
        return 1.0
    offsets = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    corners = (coords[:, None, :].astype(np.float64) + offsets[None, :, :]).reshape(-1, 2)
    corners = np.unique(corners, axis=0)
    if corners.shape[0] < 3:
        return 1.0
    try:
        hull = ConvexHull(corners)
    except QhullError:
        return 1.0
    hull_area = float(hull.volume)
    return float(coords.shape[0] / hull_area) if hull_area > 0 else 1.0


def _tumor_facing_angle_deg(vessel_2d: np.ndarray, tumor_2d: np.ndarray) -> float | None:
    if not np.any(vessel_2d) or not np.any(tumor_2d):
        return None
    vessel_center = np.argwhere(vessel_2d).astype(np.float64).mean(axis=0)
    tumor_center = np.argwhere(tumor_2d).astype(np.float64).mean(axis=0)
    vec = tumor_center - vessel_center
    if float(np.linalg.norm(vec)) == 0.0:
        return None
    return float((np.degrees(np.arctan2(vec[0], vec[1])) + 360.0) % 360.0)


def _boundary_radius_bins(
    vessel_2d: np.ndarray,
    angle_step_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    boundary = _component_boundary(vessel_2d)
    if np.count_nonzero(boundary) < 3:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
    center = np.argwhere(vessel_2d).astype(np.float64).mean(axis=0)
    coords = np.argwhere(boundary).astype(np.float64)
    vec = coords - center[None, :]
    radii = np.linalg.norm(vec, axis=1)
    valid = radii > 0
    if np.count_nonzero(valid) < 3:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
    vec = vec[valid]
    radii = radii[valid]
    angles = (np.degrees(np.arctan2(vec[:, 0], vec[:, 1])) + 360.0) % 360.0
    bin_count = max(1, int(round(360.0 / angle_step_deg)))
    binned_angle: list[float] = []
    binned_radius: list[float] = []
    bin_ids = np.floor(angles / angle_step_deg).astype(int) % bin_count
    for bin_id in range(bin_count):
        values = radii[bin_ids == bin_id]
        if values.size:
            binned_angle.append(float((bin_id + 0.5) * angle_step_deg))
            binned_radius.append(float(np.median(values)))
    return np.asarray(binned_angle, dtype=np.float64), np.asarray(binned_radius, dtype=np.float64)


def _plane_wall_irregularity_sd_mm(
    vessel_2d: np.ndarray,
    tumor_2d: np.ndarray,
    plane_spacing_mm: float,
    angle_step_deg: float = 10.0,
    tumor_facing_tolerance_deg: float = 30.0,
) -> float:
    tumor_angle = _tumor_facing_angle_deg(vessel_2d, tumor_2d)
    if tumor_angle is None:
        return 0.0
    angles, radii_px = _boundary_radius_bins(vessel_2d, angle_step_deg)
    if radii_px.size < 3:
        return 0.0
    sector = _angle_difference_deg(angles, tumor_angle) <= tumor_facing_tolerance_deg
    if np.count_nonzero(sector) < 3:
        sector = _angle_difference_deg(angles, tumor_angle) <= max(45.0, tumor_facing_tolerance_deg)
    values = radii_px[sector]
    if values.size < 3:
        return 0.0
    return float(np.std(values * plane_spacing_mm))


def _plane_lumen_metrics(
    vessel_2d: np.ndarray,
    tumor_2d: np.ndarray,
    plane_spacing_mm: float,
    tumor_facing_tolerance_deg: float = 30.0,
    wall_angle_step_deg: float = 10.0,
) -> dict[str, float | bool]:
    vessel = np.asarray(vessel_2d) > 0
    tumor = np.asarray(tumor_2d) > 0
    coords = np.argwhere(vessel).astype(np.float64)
    if coords.shape[0] == 0:
        return {
            "area_mm2": 0.0,
            "equivalent_diameter_mm": float("nan"),
            "major_diameter_mm": float("nan"),
            "minor_diameter_mm": float("nan"),
            "axis_ratio": float("nan"),
            "eccentricity": float("nan"),
            "teardrop_eccentricity": float("nan"),
            "circularity": float("nan"),
            "solidity": float("nan"),
            "indentation_depth_mm": 0.0,
            "wall_irregularity_sd_mm": 0.0,
            "teardrop_tumor_facing_concavity": False,
            "teardrop_slitlike_tumor_facing_concavity": False,
        }

    area_mm2 = float(coords.shape[0]) * plane_spacing_mm**2
    equivalent_diameter_mm = float(2.0 * math.sqrt(area_mm2 / math.pi))
    pts_mm = coords * plane_spacing_mm
    centered = pts_mm - pts_mm.mean(axis=0, keepdims=True)
    if coords.shape[0] >= 2:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        projected = centered @ vh.T
        extents = projected.max(axis=0) - projected.min(axis=0)
        major = float(max(extents[0], plane_spacing_mm))
        minor = float(max(extents[1] if extents.shape[0] > 1 else plane_spacing_mm, plane_spacing_mm))
    else:
        major = minor = plane_spacing_mm
    if major < minor:
        major, minor = minor, major
    axis_ratio = float(minor / major) if major > 0 else float("nan")
    eccentricity = float(math.sqrt(max(0.0, 1.0 - axis_ratio**2))) if not math.isnan(axis_ratio) else float("nan")
    perimeter = _perimeter_2d(vessel, plane_spacing_mm)
    circularity = float(4.0 * math.pi * area_mm2 / (perimeter**2)) if perimeter > 0 else 1.0
    solidity = _solidity_2d(vessel)

    tumor_angle = _tumor_facing_angle_deg(vessel, tumor)
    angles, radii_px = _boundary_radius_bins(vessel, wall_angle_step_deg)
    indentation_depth_mm = 0.0
    tumor_facing_concavity = False
    slitlike_tumor_facing_concavity = False
    if tumor_angle is not None and radii_px.size >= 3:
        sector = _angle_difference_deg(angles, tumor_angle) <= tumor_facing_tolerance_deg
        sector_values = radii_px[sector]
        if sector_values.size:
            reference_radius_px = float(np.percentile(radii_px, 85))
            tumor_radius_px = float(np.min(sector_values))
            indentation_depth_mm = max(0.0, (reference_radius_px - tumor_radius_px) * plane_spacing_mm)
            tumor_facing_concavity = bool(indentation_depth_mm >= 1.0 and tumor_radius_px <= 0.88 * reference_radius_px)
            slitlike_tumor_facing_concavity = bool(
                indentation_depth_mm >= 2.0 and tumor_radius_px <= 0.72 * reference_radius_px
            )

    wall_sd_mm = _plane_wall_irregularity_sd_mm(
        vessel,
        tumor,
        plane_spacing_mm,
        angle_step_deg=wall_angle_step_deg,
        tumor_facing_tolerance_deg=tumor_facing_tolerance_deg,
    )
    return {
        "area_mm2": area_mm2,
        "equivalent_diameter_mm": equivalent_diameter_mm,
        "major_diameter_mm": major,
        "minor_diameter_mm": minor,
        "axis_ratio": axis_ratio,
        "eccentricity": eccentricity,
        "teardrop_eccentricity": eccentricity,
        "circularity": circularity,
        "solidity": solidity,
        "indentation_depth_mm": indentation_depth_mm,
        "wall_irregularity_sd_mm": wall_sd_mm,
        "teardrop_tumor_facing_concavity": tumor_facing_concavity,
        "teardrop_slitlike_tumor_facing_concavity": slitlike_tumor_facing_concavity,
    }


def _centerline_axis_distortion_and_kink(
    points_mm: np.ndarray,
    local_plane_mask: np.ndarray,
    reference_diameter_mm: float,
) -> tuple[float, float]:
    points = np.asarray(points_mm, dtype=np.float64)
    local = np.asarray(local_plane_mask, dtype=bool)
    if points.shape[0] < 4 or not np.any(local) or reference_diameter_mm <= 0:
        return 0.0, 0.0
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    ref_mask = ~local
    if np.count_nonzero(ref_mask) < 4:
        ref_mask = np.ones(points.shape[0], dtype=bool)
        ref_mask[local] = False
    if np.count_nonzero(ref_mask) < 2:
        return 0.0, 0.0

    predicted = np.empty_like(points)
    degree = min(3, int(np.count_nonzero(ref_mask) - 1))
    for dim in range(3):
        coeff = np.polyfit(s[ref_mask], points[ref_mask, dim], deg=degree)
        predicted[:, dim] = np.polyval(coeff, s)
    deviations = np.linalg.norm(points[local] - predicted[local], axis=1)
    axis_distortion_ratio = float(deviations.max() / reference_diameter_mm) if deviations.size else 0.0

    tangents = []
    for idx in np.where(local)[0]:
        if idx <= 0 or idx >= points.shape[0] - 1:
            continue
        try:
            tangents.append(_tangent(points, int(idx)))
        except ValueError:
            continue
    kink_angle = 0.0
    if len(tangents) >= 2:
        arr = np.asarray(tangents, dtype=np.float64)
        dots = np.clip(np.abs(arr @ arr.T), -1.0, 1.0)
        kink_angle = float(np.degrees(np.arccos(dots.min())))
    return axis_distortion_ratio, kink_angle


def compute_centerline_orthogonal_deformation_metrics(
    tumor_mask: np.ndarray,
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    config: CenterlineDeformationConfig | None = None,
) -> dict[str, float | int | bool | str]:
    cfg = config or CenterlineDeformationConfig()
    result: dict[str, float | int | bool | str] = {
        "deformation_measurement_method": "unavailable",
        "valid_deformation_plane_count": 0,
        "reference_diameter_mm": float("nan"),
        "local_min_diameter_mm": float("nan"),
        "diameter_loss_ratio": float("nan"),
        "axis_distortion_ratio": float("nan"),
        "indentation_depth_ratio": float("nan"),
        "kink_angle_deg": float("nan"),
        "teardrop_eccentricity": float("nan"),
        "teardrop_tumor_facing_concavity": False,
        "teardrop_slitlike_tumor_facing_concavity": False,
        "teardrop_quantitative_flag": 0,
        "wall_irregularity_ratio": float("nan"),
        "min_axis_ratio": float("nan"),
        "min_circularity": float("nan"),
        "min_solidity": float("nan"),
        "min_minor_mm": float("nan"),
        "max_wall_irregularity_sd_mm": 0.0,
        "centerline_deformation_error_message": "",
    }
    vessel = np.asarray(vessel_mask) > 0
    tumor = np.asarray(tumor_mask) > 0
    if not np.any(vessel):
        result["centerline_deformation_error_message"] = "empty_vessel_mask"
        return result
    if not np.any(tumor):
        result["centerline_deformation_error_message"] = "empty_tumor_mask"
        return result
    try:
        points_mm, _ = extract_centerline_points(
            vessel,
            spacing_xyz_mm,
            sample_step_mm=cfg.centerline_sample_step_mm,
        )
        seg = np.linalg.norm(np.diff(points_mm, axis=0), axis=1)
        s_mm = np.concatenate([[0.0], np.cumsum(seg)])
        plane_metrics: list[dict[str, float | bool]] = []
        contact_plane = []
        near_plane = []
        dist_inside = distance_transform_edt(vessel, sampling=(spacing_xyz_mm[2], spacing_xyz_mm[1], spacing_xyz_mm[0]))

        for idx, point_mm in enumerate(points_mm):
            tangent = _tangent(points_mm, idx)
            nearest_vox = np.clip(
                np.round(
                    point_mm
                    / np.asarray([spacing_xyz_mm[2], spacing_xyz_mm[1], spacing_xyz_mm[0]], dtype=np.float64)
                ).astype(int),
                0,
                np.asarray(vessel.shape) - 1,
            )
            local_radius = float(dist_inside[tuple(nearest_vox)])
            plane_radius = max(cfg.orthogonal_plane_radius_mm, 2.5 * max(local_radius, 1.0))
            vessel_2d = _sample_plane(
                vessel,
                point_mm,
                tangent,
                spacing_xyz_mm,
                plane_radius,
                cfg.orthogonal_plane_spacing_mm,
            )
            if not np.any(vessel_2d):
                continue
            tumor_2d = _sample_plane(
                tumor,
                point_mm,
                tangent,
                spacing_xyz_mm,
                plane_radius,
                cfg.orthogonal_plane_spacing_mm,
            )
            metrics = _plane_lumen_metrics(
                vessel_2d,
                tumor_2d,
                cfg.orthogonal_plane_spacing_mm,
                tumor_facing_tolerance_deg=cfg.tumor_facing_angle_tolerance_deg,
                wall_angle_step_deg=cfg.wall_angle_step_deg,
            )
            if math.isnan(float(metrics["equivalent_diameter_mm"])):
                continue
            contact_angle, _, _ = _contact_angle_on_plane(
                vessel_2d,
                tumor_2d,
                cfg.orthogonal_plane_spacing_mm,
                cfg.contact_tolerance_mm,
                cfg.contact_angle_bin_deg,
                cfg.contact_angle_gap_merge_deg,
            )
            near_angle, _, _ = _contact_angle_on_plane(
                vessel_2d,
                tumor_2d,
                cfg.orthogonal_plane_spacing_mm,
                cfg.near_contact_tolerance_mm,
                cfg.contact_angle_bin_deg,
                cfg.contact_angle_gap_merge_deg,
                lower_tolerance_mm=cfg.contact_tolerance_mm,
            )
            metrics["s_mm"] = float(s_mm[idx])
            plane_metrics.append(metrics)
            contact_plane.append(contact_angle > 0.0)
            near_plane.append(contact_angle > 0.0 or near_angle > 0.0)

        if len(plane_metrics) < cfg.min_valid_plane_count:
            raise ValueError("too_few_valid_deformation_planes")

        s_arr = np.asarray([float(item["s_mm"]) for item in plane_metrics], dtype=np.float64)
        near_arr = np.asarray(near_plane, dtype=bool)
        contact_arr = np.asarray(contact_plane, dtype=bool)
        local_arr = near_arr if np.any(near_arr) else contact_arr
        if not np.any(local_arr):
            local_arr = np.zeros_like(s_arr, dtype=bool)
        if np.any(local_arr):
            local_min_s = float(s_arr[local_arr].min())
            local_max_s = float(s_arr[local_arr].max())
            ref_arr = (s_arr <= local_min_s - cfg.reference_offset_mm) | (s_arr >= local_max_s + cfg.reference_offset_mm)
        else:
            ref_arr = np.ones_like(s_arr, dtype=bool)
        if np.count_nonzero(ref_arr) < 2:
            ref_arr = ~local_arr
        if np.count_nonzero(ref_arr) < 2:
            ref_arr = np.ones_like(s_arr, dtype=bool)

        diameters = np.asarray([float(item["equivalent_diameter_mm"]) for item in plane_metrics], dtype=np.float64)
        reference_diameter = float(np.median(diameters[ref_arr]))
        local_diameters = diameters[local_arr] if np.any(local_arr) else diameters
        local_min_diameter = float(np.min(local_diameters))
        diameter_loss_ratio = max(0.0, 1.0 - local_min_diameter / reference_diameter) if reference_diameter > 0 else float("nan")

        local_items = [item for item, is_local in zip(plane_metrics, local_arr) if is_local]
        if not local_items:
            local_items = plane_metrics
        min_axis_ratio = float(np.nanmin([float(item["axis_ratio"]) for item in local_items]))
        min_circularity = float(np.nanmin([float(item["circularity"]) for item in local_items]))
        min_solidity = float(np.nanmin([float(item["solidity"]) for item in local_items]))
        min_minor_mm = float(np.nanmin([float(item["minor_diameter_mm"]) for item in local_items]))
        max_indentation_mm = float(np.nanmax([float(item["indentation_depth_mm"]) for item in local_items]))
        max_wall_sd_mm = float(np.nanmax([float(item["wall_irregularity_sd_mm"]) for item in local_items]))
        max_eccentricity = float(np.nanmax([float(item["eccentricity"]) for item in local_items]))
        tumor_facing = any(bool(item["teardrop_tumor_facing_concavity"]) for item in local_items)
        slitlike = any(bool(item["teardrop_slitlike_tumor_facing_concavity"]) for item in local_items)
        teardrop_flag = 2 if max_eccentricity >= 0.80 and slitlike else 1 if max_eccentricity >= 0.65 and tumor_facing else 0
        axis_distortion_ratio, kink_angle = _centerline_axis_distortion_and_kink(
            points_mm,
            local_plane_mask=np.isin(s_mm, s_arr[local_arr]),
            reference_diameter_mm=reference_diameter,
        )

        result.update(
            {
                "deformation_measurement_method": "centerline_orthogonal_deformation",
                "valid_deformation_plane_count": int(len(plane_metrics)),
                "reference_diameter_mm": reference_diameter,
                "local_min_diameter_mm": local_min_diameter,
                "diameter_loss_ratio": diameter_loss_ratio,
                "axis_distortion_ratio": axis_distortion_ratio,
                "indentation_depth_ratio": max_indentation_mm / reference_diameter if reference_diameter > 0 else float("nan"),
                "kink_angle_deg": kink_angle,
                "teardrop_eccentricity": max_eccentricity,
                "teardrop_tumor_facing_concavity": tumor_facing,
                "teardrop_slitlike_tumor_facing_concavity": slitlike,
                "teardrop_quantitative_flag": teardrop_flag,
                "wall_irregularity_ratio": max_wall_sd_mm / reference_diameter if reference_diameter > 0 else float("nan"),
                "min_axis_ratio": min_axis_ratio,
                "min_circularity": min_circularity,
                "min_solidity": min_solidity,
                "min_minor_mm": min_minor_mm,
                "max_wall_irregularity_sd_mm": max_wall_sd_mm,
            }
        )
        return result
    except Exception as exc:
        result["centerline_deformation_error_message"] = f"{type(exc).__name__}: {exc}"
        return result
