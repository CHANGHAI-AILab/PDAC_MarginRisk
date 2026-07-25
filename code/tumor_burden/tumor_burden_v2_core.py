from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from skimage.measure import marching_cubes, mesh_surface_area

try:
    import SimpleITK as sitk
except ModuleNotFoundError:
    sitk = None


@dataclass(frozen=True)
class TumorBurdenV2Config:
    mpd_near_contact_threshold_mm: float = 2.0


def _as_bool_mask(mask: np.ndarray | None) -> np.ndarray | None:
    if mask is None:
        return None
    return np.asarray(mask) > 0


def _spacing_xyz_to_zyx(spacing_xyz_mm: tuple[float, float, float]) -> tuple[float, float, float]:
    sx, sy, sz = (float(v) for v in spacing_xyz_mm)
    return sz, sy, sx


def _check_spacing(spacing_xyz_mm: tuple[float, float, float]) -> None:
    if len(spacing_xyz_mm) != 3:
        raise ValueError("spacing_xyz_mm must have length 3")
    if any(v <= 0 for v in spacing_xyz_mm):
        raise ValueError("spacing values must be positive")


def _append_error_message(current: str, message: str) -> str:
    if not message:
        return current
    if not current:
        return message
    parts = current.split(";")
    if message in parts:
        return current
    return f"{current};{message}"


def _nan_main_fields() -> dict[str, float]:
    return {
        "tumor_volume_ml": float("nan"),
        "3dsize": float("nan"),
        "tumor_feret_diameter_mm": float("nan"),
        "tumor_max_axial_diameter_mm": float("nan"),
        "tumor_surface_area_mm2": float("nan"),
        "tumor_surface_volume_ratio": float("nan"),
        "tumor_sphericity": float("nan"),
        "tumor_spherical_disproportion": float("nan"),
        "mpd_min_distance_to_tumor_mm": float("nan"),
        "mpd_tumor_contact_flag": float("nan"),
        "mpd_tumor_near_contact_flag": float("nan"),
        "whole_pancreas_envelope_volume_ml": float("nan"),
        "whole_pancreas_envelope_components": float("nan"),
        "residual_pancreas_label2_volume_ml": float("nan"),
        "tumor_to_whole_pancreas_envelope_ratio": float("nan"),
        "tumor_convex_hull_volume_ml": float("nan"),
        "tumor_solidity": float("nan"),
        "tumor_convexity_defect_volume_ml": float("nan"),
        "tumor_convexity_defect_ratio": float("nan"),
        "tumor_pancreas_surface_contact_area_mm2": float("nan"),
    }


def _mask_volume_mm3(mask: np.ndarray, voxel_volume_mm3: float) -> float:
    return float(np.count_nonzero(mask) * voxel_volume_mm3)


def _max_pairwise_distance_mm(coords_mm: np.ndarray) -> float:
    if len(coords_mm) < 2:
        return 0.0
    if len(coords_mm) == 2:
        return float(np.linalg.norm(coords_mm[0] - coords_mm[1]))
    try:
        hull = ConvexHull(coords_mm)
        work = coords_mm[hull.vertices]
    except Exception:
        work = coords_mm
    if len(work) < 2:
        return 0.0
    return float(pdist(work).max())


def _max_axial_diameter_mm(mask: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> float:
    sx, sy, _ = spacing_xyz_mm
    best = 0.0
    for z in range(mask.shape[0]):
        coords = np.argwhere(mask[z, :, :])
        if len(coords) < 2:
            continue
        coords_mm = coords.astype(np.float64) * np.asarray([sy, sx], dtype=np.float64)
        best = max(best, _max_pairwise_distance_mm(coords_mm))
    return float(best) if best > 0 else 0.0


def _surface_area_mm2(mask: np.ndarray, spacing_zyx_mm: tuple[float, float, float]) -> float:
    padded = np.pad(mask.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)
    verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=spacing_zyx_mm)
    return float(mesh_surface_area(verts, faces))


def _tumor_convexity_metrics(
    mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    tumor_volume_ml: float,
) -> dict[str, float]:
    result = {
        "tumor_convex_hull_volume_ml": float("nan"),
        "tumor_solidity": float("nan"),
        "tumor_convexity_defect_volume_ml": float("nan"),
        "tumor_convexity_defect_ratio": float("nan"),
    }
    sz, sy, sx = _spacing_xyz_to_zyx(spacing_xyz_mm)
    surface_mask = mask & (~binary_erosion(mask, structure=np.ones((3, 3, 3), dtype=bool), border_value=0))
    surface_coords = np.argwhere(surface_mask)
    if surface_coords.shape[0] == 0:
        return result
    offsets = np.asarray(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=np.float64,
    )
    corners = (surface_coords[:, None, :].astype(np.float64) + offsets[None, :, :]).reshape(-1, 3)
    corners *= np.asarray([sz, sy, sx], dtype=np.float64)
    corners = np.unique(corners, axis=0)
    if corners.shape[0] < 4:
        return result
    hull = ConvexHull(corners)
    hull_volume_ml = float(hull.volume) / 1000.0
    if hull_volume_ml <= 0:
        return result
    solidity = tumor_volume_ml / hull_volume_ml
    defect_volume_ml = max(hull_volume_ml - tumor_volume_ml, 0.0)
    defect_ratio = defect_volume_ml / hull_volume_ml
    result["tumor_convex_hull_volume_ml"] = hull_volume_ml
    result["tumor_solidity"] = float(solidity)
    result["tumor_convexity_defect_volume_ml"] = float(defect_volume_ml)
    result["tumor_convexity_defect_ratio"] = float(defect_ratio)
    return result


def _tumor_pancreas_contact_area_mm2(
    tumor: np.ndarray,
    pancreas: np.ndarray | None,
    spacing_xyz_mm: tuple[float, float, float],
) -> float:
    if pancreas is None or not np.any(pancreas):
        return float("nan")
    spacing_x_mm, spacing_y_mm, spacing_z_mm = spacing_xyz_mm
    residual = pancreas & (~tumor)
    if not np.any(residual):
        return 0.0
    contact_area_mm2 = 0.0
    contact_z = ((tumor[:-1, :, :] & residual[1:, :, :]) | (residual[:-1, :, :] & tumor[1:, :, :]))
    contact_area_mm2 += float(np.count_nonzero(contact_z)) * spacing_y_mm * spacing_x_mm
    contact_y = ((tumor[:, :-1, :] & residual[:, 1:, :]) | (residual[:, :-1, :] & tumor[:, 1:, :]))
    contact_area_mm2 += float(np.count_nonzero(contact_y)) * spacing_z_mm * spacing_x_mm
    contact_x = ((tumor[:, :, :-1] & residual[:, :, 1:]) | (residual[:, :, :-1] & tumor[:, :, 1:]))
    contact_area_mm2 += float(np.count_nonzero(contact_x)) * spacing_z_mm * spacing_y_mm
    return float(contact_area_mm2)


def _feret_diameter_mm(
    mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    direction: tuple[float, ...] | None = None,
    origin: tuple[float, ...] | None = None,
) -> float:
    if sitk is None:
        raise RuntimeError("SimpleITK is required for tumor_feret_diameter_mm")
    sitk_img = sitk.GetImageFromArray(mask.astype(np.uint8))
    sitk_img.SetSpacing(tuple(float(v) for v in spacing_xyz_mm))
    if direction is not None:
        sitk_img.SetDirection(tuple(float(v) for v in direction))
    if origin is not None:
        sitk_img.SetOrigin(tuple(float(v) for v in origin))
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.ComputeFeretDiameterOn()
    stats.Execute(sitk_img)
    if not stats.HasLabel(1):
        return float("nan")
    return float(stats.GetFeretDiameter(1))


def extract_tumor_burden_v2_features(
    tumor_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    pancreas_mask: np.ndarray | None = None,
    mpd_mask: np.ndarray | None = None,
    stone_mask: np.ndarray | None = None,
    direction: tuple[float, ...] | None = None,
    origin: tuple[float, ...] | None = None,
    config: TumorBurdenV2Config | None = None,
) -> dict[str, float | int | str]:
    cfg = config or TumorBurdenV2Config()
    _check_spacing(spacing_xyz_mm)

    tumor = _as_bool_mask(tumor_mask)
    pancreas = _as_bool_mask(pancreas_mask)
    mpd = _as_bool_mask(mpd_mask)
    stone = _as_bool_mask(stone_mask)
    spacing_zyx_mm = _spacing_xyz_to_zyx(spacing_xyz_mm)
    voxel_volume_mm3 = float(np.prod(np.asarray(spacing_xyz_mm, dtype=np.float64)))

    features: dict[str, float | int | str] = {
        "surface_area_method": "marching_cubes",
        "feret_method": "SimpleITK_FeretDiameter",
        "pancreas_label2_mask_dilation_mm": 0.0,
        "mpd_near_contact_threshold_mm": cfg.mpd_near_contact_threshold_mm,
        "tumor_voxel_count": int(np.count_nonzero(tumor)),
        "tumor_volume_mm3": float("nan"),
        "whole_pancreas_envelope_components": "",
        "error_message": "",
    }
    features.update(_nan_main_fields())

    if not np.any(tumor):
        features["error_message"] = "empty tumor mask"
        return features

    tumor_volume_mm3 = _mask_volume_mm3(tumor, voxel_volume_mm3)
    tumor_volume_ml = tumor_volume_mm3 / 1000.0
    features["tumor_volume_mm3"] = tumor_volume_mm3
    features["tumor_volume_ml"] = tumor_volume_ml

    try:
        feret = _feret_diameter_mm(tumor, spacing_xyz_mm, direction=direction, origin=origin)
    except Exception:
        feret = float("nan")
        features["error_message"] = _append_error_message(str(features["error_message"]), "feret_failed")
    features["tumor_feret_diameter_mm"] = feret
    features["3dsize"] = feret

    features["tumor_max_axial_diameter_mm"] = _max_axial_diameter_mm(tumor, spacing_xyz_mm)

    try:
        surface_area = _surface_area_mm2(tumor, spacing_zyx_mm)
    except Exception:
        surface_area = float("nan")
        features["error_message"] = _append_error_message(str(features["error_message"]), "surface_area_failed")
    features["tumor_surface_area_mm2"] = surface_area

    if surface_area > 0:
        features["tumor_surface_volume_ratio"] = surface_area / tumor_volume_mm3
        sphericity = (np.pi ** (1.0 / 3.0)) * ((6.0 * tumor_volume_mm3) ** (2.0 / 3.0)) / surface_area
        features["tumor_sphericity"] = float(sphericity)
        features["tumor_spherical_disproportion"] = float(1.0 / sphericity) if sphericity > 0 else float("nan")
        if sphericity > 1.05:
            features["error_message"] = _append_error_message(
                str(features["error_message"]),
                "sphericity_out_of_range_warning",
            )

    try:
        features.update(_tumor_convexity_metrics(tumor, spacing_xyz_mm, tumor_volume_ml))
    except (ValueError, QhullError, RuntimeError):
        features["error_message"] = _append_error_message(str(features["error_message"]), "convex_hull_failed")

    if mpd is not None and np.any(mpd):
        if np.any(tumor & mpd):
            features["mpd_min_distance_to_tumor_mm"] = 0.0
            features["mpd_tumor_contact_flag"] = 1
            features["mpd_tumor_near_contact_flag"] = 0
        else:
            dist_map = distance_transform_edt(~tumor, sampling=spacing_zyx_mm)
            mpd_distance = float(dist_map[mpd].min())
            features["mpd_min_distance_to_tumor_mm"] = mpd_distance
            features["mpd_tumor_contact_flag"] = 0
            features["mpd_tumor_near_contact_flag"] = int(mpd_distance <= cfg.mpd_near_contact_threshold_mm)

    if pancreas is not None and np.any(pancreas):
        whole_masks: list[tuple[str, np.ndarray]] = [("label2", pancreas), ("tumor", tumor)]
        if mpd is not None and np.any(mpd):
            whole_masks.append(("label1", mpd))
        if stone is not None and np.any(stone):
            whole_masks.append(("label3", stone))
        whole_pancreas_envelope_mask = np.zeros_like(tumor, dtype=bool)
        for _, mask in whole_masks:
            whole_pancreas_envelope_mask |= mask
        whole_pancreas_envelope_volume_ml = _mask_volume_mm3(whole_pancreas_envelope_mask, voxel_volume_mm3) / 1000.0
        features["whole_pancreas_envelope_volume_ml"] = whole_pancreas_envelope_volume_ml
        ordered_components = [name for name in ("label1", "label2", "label3", "tumor") if any(name == n for n, _ in whole_masks)]
        features["whole_pancreas_envelope_components"] = "+".join(ordered_components)
        residual_pancreas_mask = pancreas & (~tumor)
        residual_pancreas_volume_ml = _mask_volume_mm3(residual_pancreas_mask, voxel_volume_mm3) / 1000.0
        features["residual_pancreas_label2_volume_ml"] = residual_pancreas_volume_ml
        if whole_pancreas_envelope_volume_ml > 0:
            features["tumor_to_whole_pancreas_envelope_ratio"] = tumor_volume_ml / whole_pancreas_envelope_volume_ml

    try:
        features["tumor_pancreas_surface_contact_area_mm2"] = _tumor_pancreas_contact_area_mm2(
            tumor,
            pancreas,
            spacing_xyz_mm,
        )
    except Exception:
        features["error_message"] = _append_error_message(str(features["error_message"]), "tumor_pancreas_contact_area_failed")

    return features
