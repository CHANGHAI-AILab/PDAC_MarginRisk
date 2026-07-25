from __future__ import annotations

import argparse
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parent
CORE_SCRIPTS_DIR = None
for candidate in (
    PROJECT_ROOT,
    PROJECT_ROOT / "scripts",
    PROJECT_ROOT.parent / "scripts",
    PROJECT_ROOT.parent.parent / "scripts",
):
    if candidate.exists():
        CORE_SCRIPTS_DIR = candidate
        break
if CORE_SCRIPTS_DIR is None:
    raise RuntimeError("Could not locate vascular_deformation module directory")
if str(CORE_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_SCRIPTS_DIR))

from vessel_deformation_core import (
    VESSEL_LABEL_MAP,
    _derive_smpv_confluence_mask,
    _local_surface_segment_mask,
    _surface_contact_geometry,
    _surface_area_mm2,
)


ALGORITHM_VERSION = "vessel_surface_ratio_only_v4_mesh_face_projection_tributary_pruned"

OUTPUT_FIELDS = [
    "case_id",
    "vessel_name",
    "tumor_mask_path",
    "vessel_mask_path",
    "contact_surface_area_mm2",
    "vessel_surface_area_mm2",
    "vessel_surface_involved_ratio_pct",
    "algorithm_version",
    "error_message",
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


def _load_image(path: Path) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")
    arr = sitk.GetArrayFromImage(img)
    spacing_xyz = tuple(float(v) for v in img.GetSpacing())
    direction = tuple(float(v) for v in img.GetDirection())
    origin = tuple(float(v) for v in img.GetOrigin())
    return arr, spacing_xyz, direction, origin, arr.shape


def _ratio_row(
    case_id: str,
    vessel_name: str,
    tumor_mask_path: Path,
    vessel_mask_path: Path,
    tumor_mask: np.ndarray,
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
) -> dict[str, object]:
    contact_tolerance_mm = 1.5
    surface_geometry = _surface_contact_geometry(
        tumor_mask,
        vessel_mask,
        spacing_xyz_mm,
        contact_tolerance_mm=contact_tolerance_mm,
        near_contact_threshold_mm=3.0,
    )
    contact_surface_area_mm2 = float(surface_geometry["contact_surface_area_mm2"])
    contact_mask = np.asarray(surface_geometry["contact_mask"], dtype=bool)
    local_surface_mask = _local_surface_segment_mask(vessel_mask, contact_mask, spacing_xyz_mm, extension_mm=20.0)
    vessel_surface_area_mm2 = _surface_area_mm2(local_surface_mask, spacing_xyz_mm)
    ratio_pct = (
        float(100.0 * contact_surface_area_mm2 / vessel_surface_area_mm2)
        if vessel_surface_area_mm2 > 0
        else float("nan")
    )
    if not math.isnan(ratio_pct) and ratio_pct > 100.0 and ratio_pct < 100.0 + 1e-9:
        ratio_pct = 100.0
    return {
        "case_id": case_id,
        "vessel_name": vessel_name,
        "tumor_mask_path": str(tumor_mask_path),
        "vessel_mask_path": str(vessel_mask_path),
        "contact_surface_area_mm2": float(contact_surface_area_mm2),
        "vessel_surface_area_mm2": float(vessel_surface_area_mm2),
        "vessel_surface_involved_ratio_pct": ratio_pct,
        "algorithm_version": ALGORITHM_VERSION,
        "error_message": "",
    }


def extract_ratio_rows_from_masks(
    tumor_mask: np.ndarray,
    vessel_multilabel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    *,
    case_id: str,
    tumor_mask_path: Path,
    vessel_mask_path: Path,
    smv_mask: np.ndarray | None = None,
) -> list[dict[str, object]]:
    tumor_mask = tumor_mask.astype(bool, copy=False)
    rows: list[dict[str, object]] = []
    for label_value, vessel_name in VESSEL_LABEL_MAP.items():
        rows.append(
            _ratio_row(
                case_id=case_id,
                vessel_name=vessel_name,
                tumor_mask_path=tumor_mask_path,
                vessel_mask_path=vessel_mask_path,
                tumor_mask=tumor_mask,
                vessel_mask=(vessel_multilabel_mask == label_value),
                spacing_xyz_mm=spacing_xyz_mm,
            )
        )

    if smv_mask is not None:
        smv_bool = smv_mask.astype(bool, copy=False)
        rows.append(
            _ratio_row(
                case_id=case_id,
                vessel_name="SMV",
                tumor_mask_path=tumor_mask_path,
                vessel_mask_path=vessel_mask_path,
                tumor_mask=tumor_mask,
                vessel_mask=smv_bool,
                spacing_xyz_mm=spacing_xyz_mm,
            )
        )

        confluence_mask = _derive_smpv_confluence_mask(
            pv_mask=(vessel_multilabel_mask == 2),
            smv_mask=smv_bool,
            spacing_xyz_mm=spacing_xyz_mm,
        )
        rows.append(
            _ratio_row(
                case_id=case_id,
                vessel_name="SMPV_confluence",
                tumor_mask_path=tumor_mask_path,
                vessel_mask_path=vessel_mask_path,
                tumor_mask=tumor_mask,
                vessel_mask=(confluence_mask if confluence_mask is not None else np.zeros_like(tumor_mask, dtype=bool)),
                spacing_xyz_mm=spacing_xyz_mm,
            )
        )
    return rows


def _process_single_case(
    tumor_mask_path: Path,
    vessel_mask_dir: Path,
    smv_mask_dir: Path | None = None,
) -> list[dict[str, object]]:
    case_id = tumor_mask_path.name.replace(".nii.gz", "")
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

    return extract_ratio_rows_from_masks(
        tumor_mask=(tumor_arr > 0),
        vessel_multilabel_mask=vessel_arr,
        spacing_xyz_mm=tumor_spacing,
        case_id=case_id,
        tumor_mask_path=tumor_mask_path,
        vessel_mask_path=vessel_mask_path,
        smv_mask=smv_mask,
    )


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
    for vessel_name in [*VESSEL_LABEL_MAP.values(), "SMV", "SMPV_confluence"]:
        rows.append(
            {
                "case_id": case_id,
                "vessel_name": vessel_name,
                "tumor_mask_path": str(tumor_mask_path),
                "vessel_mask_path": str(vessel_mask_path),
                "contact_surface_area_mm2": float("nan"),
                "vessel_surface_area_mm2": float("nan"),
                "vessel_surface_involved_ratio_pct": float("nan"),
                "algorithm_version": ALGORITHM_VERSION,
                "error_message": f"{type(exc).__name__}: {exc}",
            }
        )
    return rows


def process_cases_streaming(
    tumor_mask_dir: Path,
    vessel_mask_dir: Path,
    out_csv: Path,
    workers: int = 1,
    smv_mask_dir: Path | None = None,
) -> dict[str, int]:
    tumor_paths = sorted(tumor_mask_dir.glob("*.nii.gz"))
    if not tumor_paths:
        raise SystemExit(f"No .nii.gz files found under {tumor_mask_dir}")

    if out_csv.exists():
        out_csv.unlink()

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
    return {"success_count": success_count, "error_count": error_count}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute vessel_surface_involved_ratio_pct using mesh surface-distance tolerance."
    )
    parser.add_argument("--tumor-mask-dir", required=True)
    parser.add_argument("--vessel-mask-dir", required=True)
    parser.add_argument("--smv-mask-dir")
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    summary = process_cases_streaming(
        tumor_mask_dir=Path(args.tumor_mask_dir),
        vessel_mask_dir=Path(args.vessel_mask_dir),
        out_csv=Path(args.out_csv),
        workers=max(1, int(args.workers)),
        smv_mask_dir=Path(args.smv_mask_dir) if args.smv_mask_dir else None,
    )
    print(f"success\t{summary['success_count']}")
    print(f"errors\t{summary['error_count']}")


if __name__ == "__main__":
    main()
