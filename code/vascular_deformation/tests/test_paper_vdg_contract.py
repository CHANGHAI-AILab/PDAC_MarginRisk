from pathlib import Path
import sys

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from paper_vdg import PaperVDGMeasurement, derive_paper_vdg_grade


def _base_measurement(**overrides):
    values = dict(
        diameter_loss_ratio=0.0,
        axis_distortion_ratio=0.0,
        indentation_depth_ratio=0.0,
        kink_angle_deg=0.0,
        teardrop_eccentricity=0.0,
        teardrop_tumor_facing_concavity=False,
        teardrop_slitlike_tumor_facing_concavity=False,
        wall_irregularity_ratio=0.0,
        near_occlusion=False,
        deformation_length_mm=0.0,
    )
    values.update(overrides)
    return PaperVDGMeasurement(**values)


def test_paper_vdg_requires_continuous_wall_irregularity_ratio():
    with pytest.raises(ValueError, match="wall_irregularity_ratio"):
        PaperVDGMeasurement.from_mapping(
            {
                "diameter_loss_ratio": 0.0,
                "axis_distortion_ratio": 0.0,
                "indentation_depth_ratio": 0.0,
                "kink_angle_deg": 0.0,
                "teardrop_eccentricity": 0.0,
                "teardrop_tumor_facing_concavity": False,
                "teardrop_slitlike_tumor_facing_concavity": False,
                "legacy_wall_irregularity_binary_flag": 1,
                "near_occlusion": False,
                "deformation_length_mm": 0.0,
            }
        )


def test_paper_vdg_wall_irregularity_uses_locked_continuous_thresholds():
    assert derive_paper_vdg_grade(_base_measurement(wall_irregularity_ratio=0.06)) == 0
    assert derive_paper_vdg_grade(_base_measurement(wall_irregularity_ratio=0.061)) == 2
    assert derive_paper_vdg_grade(_base_measurement(wall_irregularity_ratio=0.12)) == 3
    assert derive_paper_vdg_grade(_base_measurement(wall_irregularity_ratio=0.20)) == 4


def test_paper_vdg_teardrop_requires_tumor_facing_concavity():
    eccentric_only = _base_measurement(teardrop_eccentricity=0.90)
    tumor_facing = _base_measurement(
        teardrop_eccentricity=0.65,
        teardrop_tumor_facing_concavity=True,
    )
    slitlike = _base_measurement(
        teardrop_eccentricity=0.80,
        teardrop_tumor_facing_concavity=True,
        teardrop_slitlike_tumor_facing_concavity=True,
    )

    assert derive_paper_vdg_grade(eccentric_only) == 0
    assert derive_paper_vdg_grade(tumor_facing) == 3
    assert derive_paper_vdg_grade(slitlike) == 4


def test_paper_vdg_escalates_three_simultaneous_high_grade_triggers_to_grade_4():
    measurement = _base_measurement(
        diameter_loss_ratio=0.30,
        axis_distortion_ratio=0.15,
        indentation_depth_ratio=0.20,
    )

    assert derive_paper_vdg_grade(measurement) == 4


def test_paper_vdg_keeps_borderline_grade_2_as_explicit_noninvented_input():
    measurement = _base_measurement(borderline_high_grade_component_without_support=True)

    assert derive_paper_vdg_grade(measurement) == 2


def test_paper_vdg_assigns_grade_2_above_half_high_grade_threshold():
    assert derive_paper_vdg_grade(_base_measurement(diameter_loss_ratio=0.15)) == 0
    assert derive_paper_vdg_grade(_base_measurement(diameter_loss_ratio=0.151)) == 2
    assert derive_paper_vdg_grade(
        _base_measurement(
            teardrop_eccentricity=0.33,
            teardrop_tumor_facing_concavity=True,
        )
    ) == 2
