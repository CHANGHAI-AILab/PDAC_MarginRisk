from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping


VDG3_DIAMETER_LOSS_RATIO = 0.30
VDG3_AXIS_DISTORTION_RATIO = 0.15
VDG3_INDENTATION_DEPTH_RATIO = 0.20
VDG3_KINK_ANGLE_DEG = 25.0
VDG3_TEARDROP_ECCENTRICITY = 0.65
VDG3_WALL_IRREGULARITY_RATIO = 0.12

VDG4_DIAMETER_LOSS_RATIO = 0.60
VDG4_AXIS_DISTORTION_RATIO = 0.30
VDG4_INDENTATION_DEPTH_RATIO = 0.40
VDG4_KINK_ANGLE_DEG = 45.0
VDG4_TEARDROP_ECCENTRICITY = 0.80
VDG4_WALL_IRREGULARITY_RATIO = 0.20
VDG4_LONG_SEGMENT_MM = 20.0

ARTERIAL_VESSELS = {"SMA", "CA", "CHA"}
VENOUS_VESSELS = {"SMV", "PV", "SMPV_confluence"}


@dataclass(frozen=True)
class PaperVDGMeasurement:
    diameter_loss_ratio: float
    axis_distortion_ratio: float
    indentation_depth_ratio: float
    kink_angle_deg: float
    teardrop_eccentricity: float
    teardrop_tumor_facing_concavity: bool
    teardrop_slitlike_tumor_facing_concavity: bool
    wall_irregularity_ratio: float
    near_occlusion: bool
    deformation_length_mm: float
    assessable: bool = True
    borderline_high_grade_component_without_support: bool = False
    minimal_contour_irregularity_or_uncertainty: bool = False

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "PaperVDGMeasurement":
        if "wall_irregularity_ratio" not in values and "legacy_wall_irregularity_binary_flag" in values:
            raise ValueError(
                "wall_irregularity_ratio is required; legacy_wall_irregularity_binary_flag "
                "is not a valid VDG input"
            )
        required = [
            "diameter_loss_ratio",
            "axis_distortion_ratio",
            "indentation_depth_ratio",
            "kink_angle_deg",
            "teardrop_eccentricity",
            "teardrop_tumor_facing_concavity",
            "teardrop_slitlike_tumor_facing_concavity",
            "wall_irregularity_ratio",
            "near_occlusion",
            "deformation_length_mm",
        ]
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"missing required paper VDG inputs: {', '.join(missing)}")
        kwargs = {key: values[key] for key in required}
        for optional in [
            "assessable",
            "borderline_high_grade_component_without_support",
            "minimal_contour_irregularity_or_uncertainty",
        ]:
            if optional in values:
                kwargs[optional] = values[optional]
        return cls(**kwargs)

    def __post_init__(self) -> None:
        for name in [
            "diameter_loss_ratio",
            "axis_distortion_ratio",
            "indentation_depth_ratio",
            "kink_angle_deg",
            "teardrop_eccentricity",
            "wall_irregularity_ratio",
            "deformation_length_mm",
        ]:
            value = getattr(self, name)
            if isinstance(value, bool):
                raise ValueError(f"{name} must be a continuous numeric value, not a boolean flag")
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative value")
            object.__setattr__(self, name, value)
        for name in [
            "teardrop_tumor_facing_concavity",
            "teardrop_slitlike_tumor_facing_concavity",
            "near_occlusion",
            "assessable",
            "borderline_high_grade_component_without_support",
            "minimal_contour_irregularity_or_uncertainty",
        ]:
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean value")


def paper_vdg3_trigger_count(measurement: PaperVDGMeasurement) -> int:
    return sum(
        [
            measurement.diameter_loss_ratio >= VDG3_DIAMETER_LOSS_RATIO,
            measurement.axis_distortion_ratio >= VDG3_AXIS_DISTORTION_RATIO,
            measurement.indentation_depth_ratio >= VDG3_INDENTATION_DEPTH_RATIO,
            measurement.kink_angle_deg >= VDG3_KINK_ANGLE_DEG,
            (
                measurement.teardrop_eccentricity >= VDG3_TEARDROP_ECCENTRICITY
                and measurement.teardrop_tumor_facing_concavity
            ),
            measurement.wall_irregularity_ratio >= VDG3_WALL_IRREGULARITY_RATIO,
        ]
    )


def paper_vdg4_severe_trigger_present(measurement: PaperVDGMeasurement) -> bool:
    return any(
        [
            measurement.near_occlusion,
            measurement.diameter_loss_ratio >= VDG4_DIAMETER_LOSS_RATIO,
            measurement.axis_distortion_ratio >= VDG4_AXIS_DISTORTION_RATIO,
            measurement.indentation_depth_ratio >= VDG4_INDENTATION_DEPTH_RATIO,
            measurement.kink_angle_deg >= VDG4_KINK_ANGLE_DEG,
            (
                measurement.teardrop_eccentricity >= VDG4_TEARDROP_ECCENTRICITY
                and measurement.teardrop_slitlike_tumor_facing_concavity
            ),
            measurement.wall_irregularity_ratio >= VDG4_WALL_IRREGULARITY_RATIO,
            measurement.deformation_length_mm > VDG4_LONG_SEGMENT_MM,
        ]
    )


def paper_vdg2_mild_trigger_present(measurement: PaperVDGMeasurement) -> bool:
    return any(
        [
            measurement.diameter_loss_ratio > 0.5 * VDG3_DIAMETER_LOSS_RATIO,
            measurement.axis_distortion_ratio > 0.5 * VDG3_AXIS_DISTORTION_RATIO,
            measurement.indentation_depth_ratio > 0.5 * VDG3_INDENTATION_DEPTH_RATIO,
            measurement.kink_angle_deg > 0.5 * VDG3_KINK_ANGLE_DEG,
            (
                measurement.teardrop_eccentricity > 0.5 * VDG3_TEARDROP_ECCENTRICITY
                and measurement.teardrop_tumor_facing_concavity
            ),
            measurement.wall_irregularity_ratio > 0.5 * VDG3_WALL_IRREGULARITY_RATIO,
        ]
    )


def derive_paper_vdg_grade(measurement: PaperVDGMeasurement) -> int:
    if not measurement.assessable:
        return 9
    high_grade_count = paper_vdg3_trigger_count(measurement)
    if paper_vdg4_severe_trigger_present(measurement) or high_grade_count >= 3:
        return 4
    if high_grade_count >= 1:
        return 3
    if paper_vdg2_mild_trigger_present(measurement) or measurement.borderline_high_grade_component_without_support:
        return 2
    if measurement.minimal_contour_irregularity_or_uncertainty:
        return 1
    return 0


def derive_patient_level_phenotype(vessel_grades: Mapping[str, int | float]) -> str:
    arterial_high_grade = any(vessel_grades.get(vessel) in {3, 4} for vessel in ARTERIAL_VESSELS)
    venous_high_grade = any(vessel_grades.get(vessel) in {3, 4} for vessel in VENOUS_VESSELS)
    if arterial_high_grade and venous_high_grade:
        return "A+V"
    if arterial_high_grade:
        return "A-pure"
    if venous_high_grade:
        return "V"
    return "0"
