from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, label
from scipy.spatial.distance import pdist
from skimage.measure import marching_cubes, mesh_surface_area

try:
    import SimpleITK as sitk
except ModuleNotFoundError:
    sitk = None


@dataclass(frozen=True)
class PrimaryTumorBurdenConfig:
    axis_order: str = "XYZ"
    axial_axis: int = 2
    keep_largest_component: bool = False
    require_exact_feret: bool = True
    max_surface_points: int = 8000
    random_seed: int = 20260430
    qc_small_component_volume_ml_threshold: float = 0.5


def _as_bool_mask(mask: np.ndarray) -> np.ndarray:
    return np.asarray(mask) > 0


def keep_largest_component(tumor_mask: np.ndarray) -> np.ndarray:
    labeled, n = label(_as_bool_mask(tumor_mask))
    if n == 0:
        return _as_bool_mask(tumor_mask)

    sizes = np.array([(labeled == i).sum() for i in range(1, n + 1)], dtype=np.int64)
    largest_id = int(np.argmax(sizes)) + 1
    return labeled == largest_id


def calc_tumor_volume_ml(tumor_mask: np.ndarray, spacing: tuple[float, float, float]) -> float:
    voxel_count = int(np.count_nonzero(_as_bool_mask(tumor_mask)))
    voxel_volume_mm3 = float(np.prod(np.asarray(spacing, dtype=float)))
    return float(voxel_count * voxel_volume_mm3 / 1000.0)


def get_surface_points(mask: np.ndarray) -> np.ndarray:
    mask = _as_bool_mask(mask)
    if not np.any(mask):
        return np.empty((0, 3), dtype=np.int64)
    eroded = binary_erosion(mask)
    surface = mask & (~eroded)
    return np.argwhere(surface)


def calc_max_diameter_3d_mm(
    tumor_mask: np.ndarray,
    spacing: tuple[float, float, float],
    require_exact_feret: bool = True,
    max_points: int = 8000,
    random_seed: int = 20260430,
) -> float:
    mask = _as_bool_mask(tumor_mask)
    if not np.any(mask):
        return float("nan")

    if sitk is not None:
        sitk_arr = np.transpose(mask.astype(np.uint8), (2, 1, 0))
        sitk_img = sitk.GetImageFromArray(sitk_arr)
        sitk_img.SetSpacing(tuple(float(x) for x in spacing))
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.ComputeFeretDiameterOn()
        stats.Execute(sitk_img)
        if stats.HasLabel(1):
            return float(stats.GetFeretDiameter(1))

    if require_exact_feret:
        raise RuntimeError("SimpleITK is required for exact Feret diameter output in this project.")

    surface_coords = get_surface_points(tumor_mask)
    if len(surface_coords) < 2:
        return float("nan")

    coords_mm = surface_coords.astype(np.float64) * np.asarray(spacing, dtype=float)
    if len(coords_mm) > max_points:
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(coords_mm), max_points, replace=False)
        coords_mm = coords_mm[idx]
    return float(pdist(coords_mm).max())


def calc_bbox_size_mm(tumor_mask: np.ndarray, spacing: tuple[float, float, float]) -> tuple[float, float, float]:
    coords = np.argwhere(_as_bool_mask(tumor_mask))
    if len(coords) == 0:
        return float("nan"), float("nan"), float("nan")

    min_idx = coords.min(axis=0)
    max_idx = coords.max(axis=0)
    bbox_vox = max_idx - min_idx + 1
    bbox_mm = bbox_vox.astype(np.float64) * np.asarray(spacing, dtype=float)
    return tuple(map(float, bbox_mm))


def calc_surface_area_mm2(tumor_mask: np.ndarray, spacing: tuple[float, float, float]) -> float:
    mask = _as_bool_mask(tumor_mask).astype(np.uint8)
    if np.sum(mask) == 0:
        return float("nan")

    verts, faces, _, _ = marching_cubes(mask, level=0.5, spacing=spacing)
    return float(mesh_surface_area(verts, faces))


def calc_sphericity(volume_ml: float, surface_area_mm2: float) -> float:
    if np.isnan(surface_area_mm2) or surface_area_mm2 <= 0:
        return float("nan")
    volume_mm3 = float(volume_ml) * 1000.0
    return float((np.pi ** (1.0 / 3.0)) * ((6.0 * volume_mm3) ** (2.0 / 3.0)) / surface_area_mm2)


def calc_slice_count_and_axial_length(
    tumor_mask: np.ndarray,
    spacing: tuple[float, float, float],
    axis: int = 0,
) -> tuple[int, float]:
    mask = _as_bool_mask(tumor_mask)
    other_axes = tuple(i for i in range(3) if i != axis)
    has_tumor_per_slice = np.any(mask, axis=other_axes)
    slice_indices = np.where(has_tumor_per_slice)[0]

    if len(slice_indices) == 0:
        return 0, 0.0

    z_min = int(slice_indices.min())
    z_max = int(slice_indices.max())
    slice_count = int(len(slice_indices))
    axial_extent_mm = float((z_max - z_min + 1) * float(spacing[axis]))
    return slice_count, axial_extent_mm


def calc_component_stats(
    tumor_mask: np.ndarray,
    spacing: tuple[float, float, float],
) -> dict[str, float | int]:
    labeled, n = label(_as_bool_mask(tumor_mask))
    voxel_volume_ml = float(np.prod(np.asarray(spacing, dtype=float)) / 1000.0)

    volumes = []
    for i in range(1, n + 1):
        volumes.append(float(np.sum(labeled == i) * voxel_volume_ml))

    if not volumes:
        return {
            "tumor_component_count": 0,
            "largest_component_volume_ml": 0.0,
            "small_component_total_volume_ml": 0.0,
        }

    volumes_arr = np.asarray(volumes, dtype=float)
    return {
        "tumor_component_count": int(n),
        "largest_component_volume_ml": float(volumes_arr.max()),
        "small_component_total_volume_ml": float(volumes_arr.sum() - volumes_arr.max()),
    }


def extract_primary_tumor_burden_features(
    tumor_mask: np.ndarray,
    spacing: tuple[float, float, float],
    config: PrimaryTumorBurdenConfig | None = None,
) -> dict[str, float | int | str]:
    cfg = config or PrimaryTumorBurdenConfig()
    spacing_arr = tuple(float(x) for x in spacing)
    mask = _as_bool_mask(tumor_mask)

    features: dict[str, float | int | str] = {}
    features.update(calc_component_stats(mask, spacing_arr))

    working_mask = keep_largest_component(mask) if cfg.keep_largest_component else mask

    volume_ml = calc_tumor_volume_ml(working_mask, spacing_arr)
    bbox_0, bbox_1, bbox_2 = calc_bbox_size_mm(working_mask, spacing_arr)
    surface_area = calc_surface_area_mm2(working_mask, spacing_arr)
    sphericity = calc_sphericity(volume_ml, surface_area)
    slice_count, axial_length = calc_slice_count_and_axial_length(working_mask, spacing_arr, axis=cfg.axial_axis)

    features["tumor_volume_ml"] = volume_ml
    features["tumor_max_diameter_3d_mm"] = calc_max_diameter_3d_mm(
        working_mask,
        spacing_arr,
        require_exact_feret=cfg.require_exact_feret,
        max_points=cfg.max_surface_points,
        random_seed=cfg.random_seed,
    )
    features["tumor_bbox_axis0_mm"] = bbox_0
    features["tumor_bbox_axis1_mm"] = bbox_1
    features["tumor_bbox_axis2_mm"] = bbox_2
    features["tumor_bbox_max_mm"] = float(np.nanmax([bbox_0, bbox_1, bbox_2])) if not all(
        np.isnan(v) for v in [bbox_0, bbox_1, bbox_2]
    ) else float("nan")
    features["tumor_surface_area_mm2"] = surface_area
    features["tumor_sphericity"] = sphericity
    features["tumor_irregularity_index"] = float(1.0 - sphericity) if not np.isnan(sphericity) else float("nan")
    features["tumor_slice_count"] = slice_count
    features["tumor_axial_length_mm"] = axial_length

    features["shape_axis0"] = int(mask.shape[0])
    features["shape_axis1"] = int(mask.shape[1])
    features["shape_axis2"] = int(mask.shape[2])
    features["spacing_axis0_mm"] = float(spacing_arr[0])
    features["spacing_axis1_mm"] = float(spacing_arr[1])
    features["spacing_axis2_mm"] = float(spacing_arr[2])
    features["axis_order_assumption"] = cfg.axis_order
    features["max_diameter_algorithm"] = "SimpleITK_FeretDiameter" if cfg.require_exact_feret else "surface_pdist_fallback_allowed"

    features["qc_empty_mask"] = int(np.count_nonzero(mask) == 0)
    features["qc_multiple_components"] = int(
        features["tumor_component_count"] > 1
        and float(features["small_component_total_volume_ml"]) > cfg.qc_small_component_volume_ml_threshold
    )
    features["feature_version"] = "primary_tumor_burden_v1"
    return features
