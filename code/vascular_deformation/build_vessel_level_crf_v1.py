from __future__ import annotations

import argparse
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from vessel_deformation_core import MAIN_FIELDS, extract_vessel_rows_from_multilabel_mask


ALGORITHM_VERSION = "pdac_ct_mask_feature_extraction_public_v2"


OUTPUT_FIELDS = [
    "case_id",
    "tumor_mask_path",
    "vessel_mask_path",
    *MAIN_FIELDS,
]
BASE_VESSEL_NAMES = ["PV", "SMA", "CA", "CHA"]
DERIVED_VESSEL_NAMES = ["SMV", "SMPV_confluence"]
PATIENT_SUMMARY_FIELDS = [
    "case_id",
    "algorithm_version",
    "core_vessel_contact_count",
    "core_vessel_near_or_contact_count",
    "multi_vessel_involvement",
]


def _normalize(value: object) -> object:
    if value is None:
        return "NA"
    if isinstance(value, float) and math.isnan(value):
        return "NA"
    return value


def _append_rows(csv_path: Path, rows: list[dict[str, object]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: _normalize(row.get(k)) for k in OUTPUT_FIELDS})
        f.flush()


def _append_summary_rows(csv_path: Path, rows: list[dict[str, object]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=PATIENT_SUMMARY_FIELDS)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: _normalize(row.get(k)) for k in PATIENT_SUMMARY_FIELDS})
        f.flush()


def _patient_level_summary(case_id: str, rows: list[dict[str, object]]) -> dict[str, object]:
    row_map = {str(row.get("vessel_name")): row for row in rows}
    portal_contact = int(any(row_map.get(name, {}).get("vessel_contact_status") == 2 for name in {"PV", "SMV", "SMPV_confluence"}))
    portal_near_or_contact = int(any(row_map.get(name, {}).get("vessel_contact_status") in {1, 2} for name in {"PV", "SMV", "SMPV_confluence"}))
    other_core_names = ["SMA", "CA", "CHA"]
    other_core_contact = sum(int(row_map.get(name, {}).get("vessel_contact_status") == 2) for name in other_core_names)
    other_core_near_or_contact = sum(int(row_map.get(name, {}).get("vessel_contact_status") in {1, 2}) for name in other_core_names)
    core_contact_count = portal_contact + other_core_contact
    core_near_or_contact_count = portal_near_or_contact + other_core_near_or_contact
    return {
        "case_id": case_id,
        "algorithm_version": rows[0].get("algorithm_version", ALGORITHM_VERSION) if rows else ALGORITHM_VERSION,
        "core_vessel_contact_count": core_contact_count,
        "core_vessel_near_or_contact_count": core_near_or_contact_count,
        "multi_vessel_involvement": int(core_contact_count >= 2),
    }


def _load_image(path: Path) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")
    arr = sitk.GetArrayFromImage(img)
    spacing_xyz = tuple(float(v) for v in img.GetSpacing())
    direction = tuple(float(v) for v in img.GetDirection())
    origin = tuple(float(v) for v in img.GetOrigin())
    return arr, spacing_xyz, direction, origin, arr.shape


def _process_single_case(
    tumor_mask_path: Path,
    vessel_mask_dir: Path,
    smv_mask_dir: Path | None = None,
) -> list[dict[str, object]]:
    case_id = tumor_mask_path.name.replace(".nii.gz", "")
    def progress_logger(message: str) -> None:
        print(f"[{case_id}] {message}", file=sys.stderr, flush=True)

    vessel_mask_path = vessel_mask_dir / tumor_mask_path.name
    if not vessel_mask_path.exists():
        raise FileNotFoundError(f"missing vessel mask for {case_id}")
    smv_mask_path = smv_mask_dir / tumor_mask_path.name if smv_mask_dir is not None else None
    if smv_mask_dir is not None and smv_mask_path is not None and not smv_mask_path.exists():
        raise FileNotFoundError(f"missing smv mask for {case_id}")

    tumor_arr, tumor_spacing, tumor_direction, tumor_origin, tumor_shape = _load_image(tumor_mask_path)
    vessel_arr, vessel_spacing, vessel_direction, vessel_origin, vessel_shape = _load_image(vessel_mask_path)

    if tumor_shape != vessel_shape:
        raise ValueError(f"shape mismatch for {case_id}")
    if not np.allclose(np.asarray(tumor_spacing), np.asarray(vessel_spacing), rtol=1e-4, atol=1e-3):
        raise ValueError(f"spacing mismatch for {case_id}")
    if not np.allclose(np.asarray(tumor_direction), np.asarray(vessel_direction), rtol=1e-4, atol=1e-3):
        raise ValueError(f"direction mismatch for {case_id}")
    if not np.allclose(np.asarray(tumor_origin), np.asarray(vessel_origin), rtol=1e-4, atol=1e-3):
        raise ValueError(f"origin mismatch for {case_id}")

    smv_mask = None
    if smv_mask_path is not None:
        smv_arr, smv_spacing, smv_direction, smv_origin, smv_shape = _load_image(smv_mask_path)
        if tumor_shape != smv_shape:
            raise ValueError(f"smv shape mismatch for {case_id}")
        if not np.allclose(np.asarray(tumor_spacing), np.asarray(smv_spacing), rtol=1e-4, atol=1e-3):
            raise ValueError(f"smv spacing mismatch for {case_id}")
        if not np.allclose(np.asarray(tumor_direction), np.asarray(smv_direction), rtol=1e-4, atol=1e-3):
            raise ValueError(f"smv direction mismatch for {case_id}")
        if not np.allclose(np.asarray(tumor_origin), np.asarray(smv_origin), rtol=1e-4, atol=1e-3):
            raise ValueError(f"smv origin mismatch for {case_id}")
        smv_mask = smv_arr > 0

    vessel_rows = extract_vessel_rows_from_multilabel_mask(
        tumor_mask=(tumor_arr > 0),
        vessel_multilabel_mask=vessel_arr,
        spacing_xyz_mm=tumor_spacing,
        smv_mask=smv_mask,
        progress_logger=progress_logger,
    )
    for row in vessel_rows:
        row["case_id"] = case_id
        row["tumor_mask_path"] = str(tumor_mask_path)
        row["vessel_mask_path"] = str(vessel_mask_path)
        row["algorithm_version"] = row.get("algorithm_version", ALGORITHM_VERSION)
    return vessel_rows


def _process_single_case_star(args: tuple[Path, Path, Path | None]) -> list[dict[str, object]]:
    return _process_single_case(*args)


def _error_rows_for_case(
    tumor_mask_path: Path,
    vessel_mask_dir: Path,
    exc: Exception,
) -> list[dict[str, object]]:
    case_id = tumor_mask_path.name.replace(".nii.gz", "")
    vessel_mask_path = vessel_mask_dir / tumor_mask_path.name
    rows: list[dict[str, object]] = []
    vessel_names = list(BASE_VESSEL_NAMES)
    vessel_names.extend(DERIVED_VESSEL_NAMES)
    for vessel_name in vessel_names:
        row = {field: float("nan") for field in OUTPUT_FIELDS}
        row["case_id"] = case_id
        row["tumor_mask_path"] = str(tumor_mask_path)
        row["vessel_mask_path"] = str(vessel_mask_path)
        row["vessel_name"] = vessel_name
        row["vessel_tier"] = (
            "core"
            if vessel_name in {"PV", "SMV", "SMPV_confluence", "SMA", "CA", "CHA"}
            else "extended"
            if vessel_name in {"SMV_jejunal_trunk", "SA", "GDA", "PHA", "IPDA"}
            else "reference"
        )
        row["algorithm_version"] = ALGORITHM_VERSION
        row["error_message"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def process_cases_streaming(
    tumor_mask_dir: Path,
    vessel_mask_dir: Path,
    out_dir: Path,
    workers: int = 1,
    smv_mask_dir: Path | None = None,
) -> dict[str, int]:
    tumor_paths = sorted(tumor_mask_dir.glob("*.nii.gz"))
    if not tumor_paths:
        raise SystemExit(f"No .nii.gz files found under {tumor_mask_dir}")

    out_csv = out_dir / "vessel_level_crf_v1.csv"
    summary_csv = out_dir / "vessel_patient_level_summary_v1.csv"
    if out_csv.exists():
        out_csv.unlink()
    if summary_csv.exists():
        summary_csv.unlink()

    success_count = 0
    error_count = 0

    if workers <= 1:
        for tumor_path in tumor_paths:
            try:
                rows = _process_single_case(tumor_path, vessel_mask_dir, smv_mask_dir)
                success_count += 1
            except Exception as exc:
                rows = _error_rows_for_case(tumor_path, vessel_mask_dir, exc)
                error_count += 1
            _append_rows(out_csv, rows)
            _append_summary_rows(summary_csv, [_patient_level_summary(tumor_path.name.replace(".nii.gz", ""), rows)])
        return {"success_count": success_count, "error_count": error_count}

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(_process_single_case_star, (tumor_path, vessel_mask_dir, smv_mask_dir)): tumor_path
            for tumor_path in tumor_paths
        }
        for future in as_completed(future_map):
            tumor_path = future_map[future]
            try:
                rows = future.result()
                success_count += 1
            except Exception as exc:
                rows = _error_rows_for_case(tumor_path, vessel_mask_dir, exc)
                error_count += 1
            _append_rows(out_csv, rows)
            _append_summary_rows(summary_csv, [_patient_level_summary(tumor_path.name.replace(".nii.gz", ""), rows)])

    return {"success_count": success_count, "error_count": error_count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build vessel-level CRF with deformation fields from tumor and vessel masks.")
    parser.add_argument("--tumor-mask-dir", required=True)
    parser.add_argument("--vessel-mask-dir", required=True)
    parser.add_argument("--smv-mask-dir")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    summary = process_cases_streaming(
        tumor_mask_dir=Path(args.tumor_mask_dir),
        vessel_mask_dir=Path(args.vessel_mask_dir),
        out_dir=Path(args.out_dir),
        workers=max(1, int(args.workers)),
        smv_mask_dir=Path(args.smv_mask_dir) if args.smv_mask_dir else None,
    )
    print(f"success\t{summary['success_count']}")
    print(f"errors\t{summary['error_count']}")


if __name__ == "__main__":
    main()
