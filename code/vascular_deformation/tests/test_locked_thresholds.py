from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from centerline_contact_metrics import (
    CenterlineContactConfig,
    _contact_angle_on_plane,
    _smooth_polyline,
    compute_centerline_orthogonal_contact_metrics,
)
from build_vessel_level_crf_v1 import _patient_level_summary
from compute_vessel_surface_ratio_only import _ratio_row
from vessel_deformation_core import (
    VesselDeformationConfig,
    _contact_area_mm2,
    _contact_zone_wall_irregularity_sd_mm,
    _derive_deformation_grade,
    _empty_result,
    _local_surface_segment_mask,
    _local_slice_metrics,
    _reference_segment_mask,
    _spacing_xyz_to_zyx,
    extract_single_vessel_deformation_features,
)


def test_default_contact_thresholds_match_locked_manuscript_values():
    cfg = VesselDeformationConfig()
    centerline_cfg = CenterlineContactConfig()

    assert cfg.contact_tolerance_mm == 1.5
    assert cfg.near_contact_threshold_mm == 3.0
    assert cfg.reference_offset_mm == 20.0
    assert not hasattr(cfg, "reference_distance_mm")
    assert centerline_cfg.contact_tolerance_mm == 1.5
    assert centerline_cfg.near_contact_tolerance_mm == 3.0


def test_public_algorithm_name_does_not_claim_full_vdg_replay():
    row = _empty_result("PV")

    assert "vdg" not in row["algorithm_version"].lower()
    assert "proxy" in row["measurement_method"]


def test_surface_contact_uses_locked_distance_tolerance_not_only_adjacent_voxel_faces():
    tumor = np.zeros((5, 5, 5), dtype=bool)
    vessel = np.zeros((5, 5, 5), dtype=bool)
    vessel[2, 2, 1] = True
    tumor[2, 2, 3] = True

    contact_area = _contact_area_mm2(tumor, vessel, (1.0, 1.0, 1.0), tolerance_mm=1.5)

    assert contact_area > 0.0


def test_surface_contact_excludes_faces_beyond_locked_distance_tolerance():
    tumor = np.zeros((7, 7, 7), dtype=bool)
    vessel = np.zeros((7, 7, 7), dtype=bool)
    vessel[3, 3, 1] = True
    tumor[3, 3, 5] = True

    contact_area = _contact_area_mm2(tumor, vessel, (1.0, 1.0, 1.0), tolerance_mm=1.5)

    assert contact_area == 0.0


def test_contact_status_uses_mesh_surface_distance_not_voxel_center_distance():
    tumor = np.zeros((5, 5, 5), dtype=bool)
    vessel = np.zeros((5, 5, 5), dtype=bool)
    vessel[2, 2, 1] = True
    tumor[2, 2, 3] = True

    row = extract_single_vessel_deformation_features(
        tumor_mask=tumor,
        vessel_mask=vessel,
        spacing_xyz_mm=(1.0, 1.0, 1.0),
        vessel_name="PV",
    )

    assert row["raw_min_distance_mm"] == 1.0
    assert row["vessel_contact_status"] == 2


def test_contact_status_is_not_promoted_by_deformation_grade():
    vessel = np.zeros((21, 21, 61), dtype=bool)
    tumor = np.zeros_like(vessel)
    zz, yy = np.ogrid[:21, :21]
    for x in range(5, 56):
        radius = 3
        center_y = 10
        if 25 <= x <= 35:
            radius = 2
            center_y = 8
        vessel[:, :, x] = (zz - 10) ** 2 + (yy - center_y) ** 2 <= radius**2
    tumor[7:14, 12:18, 25:36] = True

    row = extract_single_vessel_deformation_features(
        tumor_mask=tumor,
        vessel_mask=vessel,
        spacing_xyz_mm=(1.0, 1.0, 1.0),
        vessel_name="PV",
    )

    assert row["deformation_grade"] >= 3
    assert row["vessel_contact_status"] == 2


def test_contact_area_uses_tumor_vertex_to_vessel_face_assignment_without_vessel_vertex_overcount():
    tumor = np.zeros((9, 9, 9), dtype=bool)
    vessel = np.zeros((9, 9, 9), dtype=bool)
    vessel[4, 4, 4] = True
    tumor[2, 3, 4] = True

    contact_area = _contact_area_mm2(tumor, vessel, (1.0, 1.0, 1.0), tolerance_mm=1.5)

    assert np.isclose(contact_area, np.sqrt(3.0) / 8.0)


def test_contact_lengths_are_projected_from_contact_vessel_faces_to_centerline():
    vessel = np.zeros((31, 7, 7), dtype=bool)
    tumor = np.zeros_like(vessel)
    vessel[:, 3, 3] = True
    tumor[10:15, 3, 5] = True

    row = extract_single_vessel_deformation_features(
        tumor_mask=tumor,
        vessel_mask=vessel,
        spacing_xyz_mm=(1.0, 1.0, 1.0),
        vessel_name="PV",
    )

    assert row["vessel_contact_status"] == 2
    assert row["length_measurement_method"] == "surface_contact_face_centerline_projection"
    assert row["contact_focus_count"] == 1
    assert 4.0 <= row["total_contact_length_mm"] <= 6.5


def test_centerline_contact_metrics_does_not_report_angle_plane_lengths_as_final_contact_length():
    vessel = np.zeros((31, 7, 7), dtype=bool)
    tumor = np.zeros_like(vessel)
    vessel[:, 3, 3] = True
    tumor[10:15, 3, 5] = True

    metrics = compute_centerline_orthogonal_contact_metrics(tumor, vessel, (1.0, 1.0, 1.0))

    assert metrics["length_measurement_method"] == "surface_contact_face_projection_required"
    assert metrics["axial_contact_length_mm"] == 0.0
    assert metrics["total_contact_length_mm"] == 0.0


def test_patient_summary_treats_contact_status_as_three_mutually_exclusive_surface_states():
    rows = [
        {"vessel_name": "PV", "vessel_contact_status": 3, "algorithm_version": "x"},
        {"vessel_name": "SMV", "vessel_contact_status": 1, "algorithm_version": "x"},
        {"vessel_name": "SMA", "vessel_contact_status": 2, "algorithm_version": "x"},
        {"vessel_name": "CA", "vessel_contact_status": 0, "algorithm_version": "x"},
        {"vessel_name": "CHA", "vessel_contact_status": 0, "algorithm_version": "x"},
    ]

    summary = _patient_level_summary("case001", rows)

    assert summary["core_vessel_contact_count"] == 1
    assert summary["core_vessel_near_or_contact_count"] == 2


def test_nonassessable_vessel_is_not_misclassified_as_severe_reconstructability():
    tumor = np.zeros((7, 7, 7), dtype=bool)
    vessel = np.zeros_like(tumor)
    vessel[3, 3, 3] = True
    tumor[3, 3, 5] = True

    row = extract_single_vessel_deformation_features(
        tumor_mask=tumor,
        vessel_mask=vessel,
        spacing_xyz_mm=(1.0, 1.0, 1.0),
        vessel_name="PV",
    )

    assert row["deformation_assessable"] == 0
    assert row["deformation_grade"] == 9
    assert np.isnan(row["deformation_reconstructability_impact"])
    assert np.isnan(row["vessel_reconstructable"])
    assert row["branch_or_confluence_deformation"] == 0
    assert row["reconstructability_basis"] == "not_assessable"


def test_empty_vessel_uses_nonassessable_grade_sentinel_without_severity_outputs():
    row = extract_single_vessel_deformation_features(
        tumor_mask=np.ones((5, 5, 5), dtype=bool),
        vessel_mask=np.zeros((5, 5, 5), dtype=bool),
        spacing_xyz_mm=(1.0, 1.0, 1.0),
        vessel_name="PV",
    )

    assert row["deformation_assessable"] == 0
    assert row["deformation_grade"] == 9
    assert np.isnan(row["deformation_reconstructability_impact"])
    assert np.isnan(row["vessel_reconstructable"])
    assert row["reconstructability_basis"] == "not_assessable"


def test_surface_ratio_output_uses_mesh_surface_area_field_name():
    tumor = np.zeros((5, 5, 5), dtype=bool)
    vessel = np.zeros((5, 5, 5), dtype=bool)
    vessel[2, 2, 1] = True
    tumor[2, 2, 3] = True

    row = _ratio_row(
        case_id="case001",
        vessel_name="PV",
        tumor_mask_path=Path("tumor.nii.gz"),
        vessel_mask_path=Path("vessel.nii.gz"),
        tumor_mask=tumor,
        vessel_mask=vessel,
        spacing_xyz_mm=(1.0, 1.0, 1.0),
    )

    assert "vessel_surface_area_mm2" in row
    assert "vessel_surface_area_voxel_face_mm2" not in row
    assert row["algorithm_version"] == "vessel_surface_ratio_only_v4_mesh_face_projection_tributary_pruned"


def test_surface_ratio_denominator_uses_contact_centered_20mm_local_segment():
    vessel = np.zeros((61, 5, 5), dtype=bool)
    contact = np.zeros_like(vessel)
    vessel[:, 2, 2] = True
    contact[30, 2, 2] = True

    local = _local_surface_segment_mask(vessel, contact, (1.0, 1.0, 1.0), extension_mm=20.0)

    assert local.sum() == 41
    assert not local[0, 2, 2]
    assert local[10, 2, 2]
    assert local[50, 2, 2]
    assert not local[60, 2, 2]


def test_surface_ratio_denominator_truncates_at_nearest_bifurcation():
    vessel = np.zeros((61, 21, 21), dtype=bool)
    contact = np.zeros_like(vessel)
    vessel[:, 10, 10] = True
    vessel[35, 10, 10:16] = True
    contact[30, 10, 10] = True

    local = _local_surface_segment_mask(vessel, contact, (1.0, 1.0, 1.0), extension_mm=20.0)

    assert local[10, 10, 10]
    assert local[34, 10, 10]
    assert not local[35, 10, 10]
    assert not local[35, 10, 15]
    assert not local[36, 10, 10]


def test_surface_ratio_denominator_removes_small_tributary_inside_local_segment():
    vessel = np.zeros((61, 21, 21), dtype=bool)
    contact = np.zeros_like(vessel)
    vessel[:, 10, 10] = True
    vessel[30, 10, 10:16] = True
    contact[30, 10, 10] = True

    local = _local_surface_segment_mask(vessel, contact, (1.0, 1.0, 1.0), extension_mm=20.0)

    assert local[30, 10, 10]
    assert not local[30, 10, 11]
    assert not local[30, 10, 15]


def test_surface_ratio_denominator_follows_centerline_arclength_on_curved_vessel():
    vessel = np.zeros((21, 51, 51), dtype=bool)
    contact = np.zeros_like(vessel)
    vessel[10, 5:46, 5] = True
    vessel[10, 45, 5:46] = True
    vessel[10, 5:46, 45] = True
    contact[10, 45, 25] = True

    local = _local_surface_segment_mask(vessel, contact, (1.0, 1.0, 1.0), extension_mm=20.0)

    assert local[10, 45, 5]
    assert local[10, 45, 45]
    assert not local[10, 5, 5]
    assert not local[10, 5, 45]


def test_reference_mask_uses_20mm_offset_from_contact_zone_not_5mm_tumor_distance():
    vessel = np.zeros((61, 5, 5), dtype=bool)
    contact = np.zeros_like(vessel)
    vessel[:, 2, 2] = True
    contact[29:32, 2, 2] = True

    reference = _reference_segment_mask(vessel, contact, (1.0, 1.0, 1.0), min_offset_mm=20.0)

    assert reference[9, 2, 2]
    assert not reference[10, 2, 2]
    assert not reference[49, 2, 2]
    assert reference[51, 2, 2]


def test_centerline_smoothing_uses_five_point_cubic_b_spline_kernel_not_uniform_mean():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 2.0, 0.0],
            [4.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    smoothed = _smooth_polyline(points, window=5)
    expected_center = (points * np.array([1.0, 4.0, 6.0, 4.0, 1.0])[:, None] / 16.0).sum(axis=0)
    uniform_center = points.mean(axis=0)

    assert np.allclose(smoothed[2], expected_center)
    assert not np.allclose(smoothed[2], uniform_center)


def test_centerline_contact_includes_zero_distance_and_near_contact_excludes_contact_band():
    vessel_2d = np.zeros((7, 7), dtype=bool)
    tumor_2d = np.zeros((7, 7), dtype=bool)
    vessel_2d[3, 3] = True
    tumor_2d[3, 3] = True

    contact_angle, _, _ = _contact_angle_on_plane(
        vessel_2d,
        tumor_2d,
        plane_spacing_mm=1.0,
        contact_tolerance_mm=1.5,
        contact_angle_bin_deg=5.0,
        contact_angle_gap_merge_deg=10.0,
    )
    near_angle, _, _ = _contact_angle_on_plane(
        vessel_2d,
        tumor_2d,
        plane_spacing_mm=1.0,
        contact_tolerance_mm=3.0,
        contact_angle_bin_deg=5.0,
        contact_angle_gap_merge_deg=10.0,
        lower_tolerance_mm=1.5,
    )

    assert contact_angle > 0.0
    assert near_angle == 0.0


def test_fallback_local_contact_angle_uses_locked_contact_tolerance():
    tumor = np.zeros((5, 7, 7), dtype=bool)
    vessel = np.zeros((5, 7, 7), dtype=bool)
    vessel[2, 2:5, 2:5] = True
    tumor[2, 1, 3] = True
    distance_to_tumor = distance_transform_edt(~tumor, sampling=_spacing_xyz_to_zyx((1.0, 1.0, 1.0)))

    metrics = _local_slice_metrics(
        vessel=vessel,
        local_mask=vessel,
        distance_to_tumor_mm=distance_to_tumor,
        spacing_xyz_mm=(1.0, 1.0, 1.0),
        contact_tolerance_mm=1.5,
    )

    assert metrics["circumferential_contact_angle_deg"] > 0.0


def test_vdg_grade_uses_locked_component_thresholds():
    base = dict(
        assessable=1,
        vessel_occlusion=0,
        diameter_loss_ratio=0.0,
        axis_distortion_ratio=0.0,
        indentation_depth_ratio=0.0,
        kink_angle_deg=0.0,
        teardrop_flag=0,
        wall_irregularity_ratio=0.0,
        deformation_length_mm=0.0,
        uncertainty_reason="",
    )

    assert _derive_deformation_grade(**base) == 0
    assert _derive_deformation_grade(**{**base, "diameter_loss_ratio": 0.30}) == 3
    assert _derive_deformation_grade(**{**base, "axis_distortion_ratio": 0.15}) == 3
    assert _derive_deformation_grade(**{**base, "indentation_depth_ratio": 0.20}) == 3
    assert _derive_deformation_grade(**{**base, "kink_angle_deg": 25.0}) == 3
    assert _derive_deformation_grade(**{**base, "teardrop_flag": 1}) == 3
    assert _derive_deformation_grade(**{**base, "wall_irregularity_ratio": 0.12}) == 3
    assert _derive_deformation_grade(
        **{
            **base,
            "diameter_loss_ratio": 0.30,
            "axis_distortion_ratio": 0.15,
            "indentation_depth_ratio": 0.20,
        }
    ) == 4

    assert _derive_deformation_grade(**{**base, "diameter_loss_ratio": 0.60}) == 4
    assert _derive_deformation_grade(**{**base, "axis_distortion_ratio": 0.30}) == 4
    assert _derive_deformation_grade(**{**base, "indentation_depth_ratio": 0.40}) == 4
    assert _derive_deformation_grade(**{**base, "kink_angle_deg": 45.0}) == 4
    assert _derive_deformation_grade(**{**base, "teardrop_flag": 2}) == 4
    assert _derive_deformation_grade(**{**base, "wall_irregularity_ratio": 0.20}) == 4
    assert _derive_deformation_grade(**{**base, "deformation_length_mm": 20.01}) == 4


def test_vdg_grade_assigns_grade_2_above_half_high_grade_thresholds():
    base = dict(
        assessable=1,
        vessel_occlusion=0,
        diameter_loss_ratio=0.0,
        axis_distortion_ratio=0.0,
        indentation_depth_ratio=0.0,
        kink_angle_deg=0.0,
        teardrop_flag=0,
        wall_irregularity_ratio=0.0,
        deformation_length_mm=0.0,
        uncertainty_reason="",
    )

    assert _derive_deformation_grade(**{**base, "diameter_loss_ratio": 0.15}) == 0
    assert _derive_deformation_grade(**{**base, "diameter_loss_ratio": 0.151}) == 2
    assert _derive_deformation_grade(**{**base, "axis_distortion_ratio": 0.075}) == 0
    assert _derive_deformation_grade(**{**base, "axis_distortion_ratio": 0.076}) == 2
    assert _derive_deformation_grade(**{**base, "indentation_depth_ratio": 0.101}) == 2
    assert _derive_deformation_grade(**{**base, "kink_angle_deg": 12.6}) == 2
    assert _derive_deformation_grade(**{**base, "wall_irregularity_ratio": 0.061}) == 2
    assert _derive_deformation_grade(**{**base, "uncertainty_reason": "manual_review_required"}) == 1


def test_wall_irregularity_uses_contact_zone_radial_variability():
    yy, xx = np.ogrid[:41, :41]
    center = 20
    smooth = (yy - center) ** 2 + (xx - center) ** 2 <= 10**2
    notched = smooth.copy()
    notched[(xx > center + 5) & (np.abs(yy - center) <= 3)] = False
    tumor_near = np.ones_like(smooth, dtype=bool)

    smooth_sd = _contact_zone_wall_irregularity_sd_mm(smooth, tumor_near, (1.0, 1.0))
    notched_sd = _contact_zone_wall_irregularity_sd_mm(notched, tumor_near, (1.0, 1.0))

    assert smooth_sd < 0.75
    assert notched_sd > smooth_sd + 0.75


def test_extract_single_vessel_uses_centerline_orthogonal_deformation_components_when_available():
    vessel = np.zeros((21, 21, 61), dtype=bool)
    tumor = np.zeros_like(vessel)
    zz, yy = np.ogrid[:21, :21]
    cross_section = (zz - 10) ** 2 + (yy - 10) ** 2 <= 3**2
    for x in range(5, 56):
        vessel[:, :, x] = cross_section
    tumor[7:14, 14:18, 25:36] = True

    row = extract_single_vessel_deformation_features(
        tumor_mask=tumor,
        vessel_mask=vessel,
        spacing_xyz_mm=(1.0, 1.0, 1.0),
        vessel_name="PV",
    )

    assert row["measurement_method"] == "centerline_orthogonal_deformation_v1"
    assert row["valid_deformation_plane_count"] >= 10
    assert "proxy" not in row["measurement_method"]
