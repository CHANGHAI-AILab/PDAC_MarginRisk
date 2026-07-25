from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from tumor_burden_v2_core import extract_tumor_burden_v2_features


MAIN_FIELDS = [
    "case_id",
    "tumor_mask_path",
    "has_tumor_mask",
    "has_pancreas_label2_mask",
    "has_mpd_mask",
    "has_stone_label3_mask",
    "algorithm_version",
    "error_flag",
    "error_message",
    "tumor_volume_ml",
    "3dsize",
    "tumor_feret_diameter_mm",
    "tumor_max_axial_diameter_mm",
    "tumor_surface_area_mm2",
    "tumor_surface_volume_ratio",
    "tumor_sphericity",
    "tumor_spherical_disproportion",
    "mpd_min_distance_to_tumor_mm",
    "mpd_tumor_contact_flag",
    "mpd_tumor_near_contact_flag",
    "whole_pancreas_envelope_volume_ml",
    "whole_pancreas_envelope_components",
    "residual_pancreas_label2_volume_ml",
    "tumor_to_whole_pancreas_envelope_ratio",
    "tumor_convex_hull_volume_ml",
    "tumor_solidity",
    "tumor_convexity_defect_volume_ml",
    "tumor_convexity_defect_ratio",
    "tumor_pancreas_surface_contact_area_mm2",
]


def _append_row(csv_path: Path, fieldnames: list[str], row: dict[str, object]) -> None:
    def normalize(value: object) -> object:
        if value is None:
            return "NA"
        if isinstance(value, float) and math.isnan(value):
            return "NA"
        return value

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({k: normalize(row.get(k)) for k in fieldnames})
        f.flush()


def _load_binary_mask(
    path: Path,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")
    data = sitk.GetArrayFromImage(img)
    spacing_xyz = tuple(float(v) for v in img.GetSpacing())
    direction = tuple(float(v) for v in img.GetDirection())
    origin = tuple(float(v) for v in img.GetOrigin())
    return data > 0, spacing_xyz, direction, origin, data.shape


def _load_image_mask_labels(
    path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[float, float, float],
    tuple[float, ...],
    tuple[float, ...],
    tuple[int, ...],
]:
    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")
    data = sitk.GetArrayFromImage(img)
    zooms = tuple(float(v) for v in img.GetSpacing())
    direction = tuple(float(v) for v in img.GetDirection())
    origin = tuple(float(v) for v in img.GetOrigin())
    mpd_mask = data == 1
    pancreas_label2_mask = data == 2
    stone_mask = data == 3
    return mpd_mask, pancreas_label2_mask, stone_mask, zooms, direction, origin, data.shape


def _base_row(case_id: str, tumor_mask_path: Path) -> dict[str, object]:
    return {
        "case_id": case_id,
        "tumor_mask_path": str(tumor_mask_path),
        "has_tumor_mask": 1,
        "has_pancreas_label2_mask": 0,
        "has_mpd_mask": 0,
        "has_stone_label3_mask": 0,
        "algorithm_version": "tumor_burden_v4_v1_plus_advanced_morphology",
        "error_flag": 0,
        "error_message": "",
    }


def _process_single_case(tumor_mask_path: Path, image_mask_dir: Path | None) -> dict[str, object]:
    case_id = tumor_mask_path.name.replace(".nii.gz", "")
    row = _base_row(case_id, tumor_mask_path)

    tumor_mask, tumor_zooms, tumor_direction, tumor_origin, tumor_shape = _load_binary_mask(tumor_mask_path)
    pancreas_label2_mask = None
    mpd_mask = None
    stone_mask = None

    if image_mask_dir is not None:
        image_mask_path = image_mask_dir / tumor_mask_path.name
        if image_mask_path.exists():
            (
                mpd_mask,
                pancreas_label2_mask,
                stone_mask,
                image_zooms,
                image_direction,
                image_origin,
                image_shape,
            ) = _load_image_mask_labels(image_mask_path)
            if tumor_shape != image_shape:
                raise ValueError(f"shape mismatch for {case_id}")
            if not np.allclose(np.asarray(tumor_zooms), np.asarray(image_zooms), rtol=1e-4, atol=1e-3):
                raise ValueError(f"spacing mismatch for {case_id}")
            if not np.allclose(np.asarray(tumor_direction), np.asarray(image_direction), rtol=1e-4, atol=1e-3):
                raise ValueError(f"direction mismatch for {case_id}")
            if not np.allclose(np.asarray(tumor_origin), np.asarray(image_origin), rtol=1e-4, atol=1e-3):
                raise ValueError(f"origin mismatch for {case_id}")
            row["has_pancreas_label2_mask"] = int(np.any(pancreas_label2_mask))
            row["has_mpd_mask"] = int(np.any(mpd_mask))
            row["has_stone_label3_mask"] = int(np.any(stone_mask))

    features = extract_tumor_burden_v2_features(
        tumor_mask=tumor_mask,
        spacing_xyz_mm=(tumor_zooms[0], tumor_zooms[1], tumor_zooms[2]),
        pancreas_mask=pancreas_label2_mask,
        mpd_mask=mpd_mask,
        stone_mask=stone_mask,
        direction=tumor_direction,
        origin=tumor_origin,
    )
    row.update(features)
    return row


def _process_single_case_star(args: tuple[Path, Path | None]) -> dict[str, object]:
    return _process_single_case(*args)


def _error_row_for_case(tumor_path: Path, exc: Exception) -> dict[str, object]:
    row = _base_row(tumor_path.name.replace(".nii.gz", ""), tumor_path)
    for field in MAIN_FIELDS:
        row.setdefault(field, float("nan"))
    row["case_id"] = tumor_path.name.replace(".nii.gz", "")
    row["tumor_mask_path"] = str(tumor_path)
    row["error_flag"] = 1
    row["error_message"] = f"{type(exc).__name__}: {exc}"
    return row


def process_cases_streaming_v2(
    tumor_mask_dir: Path,
    image_mask_dir: Path | None,
    out_dir: Path,
    workers: int = 1,
) -> dict[str, int]:
    tumor_paths = sorted(tumor_mask_dir.glob("*.nii.gz"))
    if not tumor_paths:
        raise SystemExit(f"No .nii.gz files found under {tumor_mask_dir}")

    main_csv = out_dir / "tumor_burden_main.csv"
    if main_csv.exists():
        main_csv.unlink()

    success_count = 0
    error_count = 0

    def write_row(row: dict[str, object]) -> None:
        _append_row(main_csv, MAIN_FIELDS, row)

    if workers <= 1:
        for tumor_path in tumor_paths:
            try:
                row = _process_single_case(tumor_path, image_mask_dir)
            except Exception as exc:
                write_row(_error_row_for_case(tumor_path, exc))
                error_count += 1
                continue
            write_row(row)
            success_count += 1
        return {"success_count": success_count, "error_count": error_count}

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(_process_single_case_star, (tumor_path, image_mask_dir)): tumor_path for tumor_path in tumor_paths
        }
        for future in as_completed(future_map):
            tumor_path = future_map[future]
            try:
                row = future.result()
            except Exception as exc:
                write_row(_error_row_for_case(tumor_path, exc))
                error_count += 1
                continue
            write_row(row)
            success_count += 1

    return {"success_count": success_count, "error_count": error_count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tumor burden v2 extraction with a single main CSV output.")
    parser.add_argument("--tumor-mask-dir", required=True)
    parser.add_argument("--image-mask-dir")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    summary = process_cases_streaming_v2(
        tumor_mask_dir=Path(args.tumor_mask_dir),
        image_mask_dir=Path(args.image_mask_dir) if args.image_mask_dir else None,
        out_dir=Path(args.out_dir),
        workers=max(1, int(args.workers)),
    )
    print(f"success\t{summary['success_count']}")
    print(f"errors\t{summary['error_count']}")


if __name__ == "__main__":
    main()
