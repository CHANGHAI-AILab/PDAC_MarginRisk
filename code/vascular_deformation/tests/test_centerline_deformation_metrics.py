from pathlib import Path
import sys

import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from centerline_deformation_metrics import (
    _centerline_axis_distortion_and_kink,
    _plane_lumen_metrics,
    _plane_wall_irregularity_sd_mm,
    compute_centerline_orthogonal_deformation_metrics,
)


def _notched_disc(notch_angle_deg: float, radius: float = 20.0, notch_inner_radius: float = 13.0) -> np.ndarray:
    yy, xx = np.ogrid[:81, :81]
    cy = cx = 40.0
    dy = yy - cy
    dx = xx - cx
    rr = np.sqrt(dy**2 + dx**2)
    angle = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    diff = np.abs(((angle - notch_angle_deg + 180.0) % 360.0) - 180.0)
    disc = rr <= radius
    notch = (diff <= 18.0) & (rr >= notch_inner_radius)
    return disc & ~notch


def _tumor_blob(angle_deg: float, radius: float = 28.0) -> np.ndarray:
    yy, xx = np.ogrid[:81, :81]
    cy = cx = 40.0
    angle_rad = np.deg2rad(angle_deg)
    ty = cy + radius * np.sin(angle_rad)
    tx = cx + radius * np.cos(angle_rad)
    return (yy - ty) ** 2 + (xx - tx) ** 2 <= 4.0**2


def test_plane_teardrop_requires_concavity_facing_tumor_with_30_degree_tolerance():
    tumor_right = _tumor_blob(0.0)
    notch_away = _notched_disc(180.0)
    notch_facing = _notched_disc(0.0)

    away = _plane_lumen_metrics(notch_away, tumor_right, plane_spacing_mm=1.0)
    facing = _plane_lumen_metrics(notch_facing, tumor_right, plane_spacing_mm=1.0)

    assert not away["teardrop_tumor_facing_concavity"]
    assert facing["teardrop_tumor_facing_concavity"]
    assert facing["teardrop_eccentricity"] > 0.0


def test_wall_irregularity_ignores_non_tumor_facing_branch_like_notch():
    tumor_right = _tumor_blob(0.0)
    notch_away = _notched_disc(180.0)
    notch_facing = _notched_disc(0.0)

    away_sd = _plane_wall_irregularity_sd_mm(notch_away, tumor_right, plane_spacing_mm=1.0)
    facing_sd = _plane_wall_irregularity_sd_mm(notch_facing, tumor_right, plane_spacing_mm=1.0)

    assert away_sd < 1.0
    assert facing_sd > away_sd + 1.0


def test_axis_distortion_and_kink_use_centerline_geometry_not_pca_axes():
    s = np.linspace(0.0, 60.0, 61)
    bowed = np.column_stack([s, np.zeros_like(s), np.zeros_like(s)])
    local = (s >= 20.0) & (s <= 40.0)
    bowed[local, 1] = 8.0 * np.sin((s[local] - 20.0) / 20.0 * np.pi)

    axis_ratio, kink_angle = _centerline_axis_distortion_and_kink(
        bowed,
        local_plane_mask=local,
        reference_diameter_mm=4.0,
    )

    assert axis_ratio > 1.5
    assert kink_angle > 20.0


def test_centerline_orthogonal_deformation_runs_on_non_axial_vessel():
    vessel = np.zeros((21, 21, 61), dtype=bool)
    tumor = np.zeros_like(vessel)
    zz, yy = np.ogrid[:21, :21]
    cross_section = (zz - 10) ** 2 + (yy - 10) ** 2 <= 3**2
    for x in range(5, 56):
        vessel[:, :, x] = cross_section
    tumor[7:14, 14:18, 25:36] = True

    metrics = compute_centerline_orthogonal_deformation_metrics(
        tumor_mask=tumor,
        vessel_mask=vessel,
        spacing_xyz_mm=(1.0, 1.0, 1.0),
    )

    assert metrics["deformation_measurement_method"] == "centerline_orthogonal_deformation"
    assert metrics["valid_deformation_plane_count"] >= 10
    assert metrics["reference_diameter_mm"] > 0.0
    assert metrics["diameter_loss_ratio"] >= 0.0
