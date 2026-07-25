from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt


FIELDS = [
    "case_id",
    "duct_mask_path",
    "tumor_mask_path",
    "has_label1_duct",
    "duct_voxel_count",
    "tumor_voxel_count",
    "overlap_voxel_count",
    "duct_minus_tumor_voxel_count",
    "duct_minus_tumor_mpdmax_mm",
    "error_message",
]


def load_image(path: Path):
    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")
    arr = sitk.GetArrayFromImage(img)
    spacing = tuple(float(v) for v in img.GetSpacing())
    direction = tuple(float(v) for v in img.GetDirection())
    origin = tuple(float(v) for v in img.GetOrigin())
    return arr, spacing, direction, origin, arr.shape


def calc_mpd_max_mm(mask: np.ndarray, spacing_xyz: tuple[float, float, float]) -> float:
    if not np.any(mask):
        return 0.0
    sx, sy, sz = (float(v) for v in spacing_xyz)
    edt = distance_transform_edt(mask.astype(bool), sampling=(sz, sy, sx))
    return float(2.0 * np.max(edt))


def process_case(tumor_path: Path, duct_dir: Path) -> dict[str, object]:
    case_id = tumor_path.name.replace(".nii.gz", "")
    duct_path = duct_dir / tumor_path.name
    row: dict[str, object] = {
        "case_id": case_id,
        "duct_mask_path": str(duct_path),
        "tumor_mask_path": str(tumor_path),
        "has_label1_duct": 0,
        "duct_voxel_count": 0,
        "tumor_voxel_count": 0,
        "overlap_voxel_count": 0,
        "duct_minus_tumor_voxel_count": 0,
        "duct_minus_tumor_mpdmax_mm": "NA",
        "error_message": "",
    }

    if not duct_path.exists():
        row["error_message"] = f"FileNotFoundError: missing duct mask: {duct_path.name}"
        return row

    try:
        duct_arr, duct_spacing, duct_direction, duct_origin, duct_shape = load_image(duct_path)
        tumor_arr, tumor_spacing, tumor_direction, tumor_origin, tumor_shape = load_image(tumor_path)

        if duct_shape != tumor_shape:
            raise ValueError("shape mismatch")
        if not np.allclose(np.asarray(duct_spacing), np.asarray(tumor_spacing), rtol=1e-4, atol=1e-3):
            raise ValueError("spacing mismatch")
        if not np.allclose(np.asarray(duct_direction), np.asarray(tumor_direction), rtol=1e-4, atol=1e-3):
            raise ValueError("direction mismatch")
        if not np.allclose(np.asarray(duct_origin), np.asarray(tumor_origin), rtol=1e-4, atol=1e-3):
            raise ValueError("origin mismatch")

        duct_mask = duct_arr == 1
        tumor_mask = tumor_arr > 0
        duct_minus_tumor = duct_mask & (~tumor_mask)

        row["has_label1_duct"] = int(np.any(duct_mask))
        row["duct_voxel_count"] = int(np.count_nonzero(duct_mask))
        row["tumor_voxel_count"] = int(np.count_nonzero(tumor_mask))
        row["overlap_voxel_count"] = int(np.count_nonzero(duct_mask & tumor_mask))
        row["duct_minus_tumor_voxel_count"] = int(np.count_nonzero(duct_minus_tumor))
        row["duct_minus_tumor_mpdmax_mm"] = calc_mpd_max_mm(duct_minus_tumor, duct_spacing)
        return row
    except Exception as exc:
        row["error_message"] = f"{type(exc).__name__}: {exc}"
        return row


def run_dataset(tumor_dir: Path, duct_dir: Path, out_csv: Path, workers: int) -> tuple[int, int]:
    tumor_paths = sorted(tumor_dir.glob("*.nii.gz"))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ok = 0
    err = 0

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

        if workers <= 1:
            for tumor_path in tumor_paths:
                row = process_case(tumor_path, duct_dir)
                writer.writerow(row)
                f.flush()
                if row["error_message"]:
                    err += 1
                else:
                    ok += 1
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                future_map = {executor.submit(process_case, tumor_path, duct_dir): tumor_path for tumor_path in tumor_paths}
                for future in as_completed(future_map):
                    row = future.result()
                    writer.writerow(row)
                    f.flush()
                    if row["error_message"]:
                        err += 1
                    else:
                        ok += 1

    return ok, err


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute duct_minus_tumor_mpdmax_mm from label-1 duct masks.")
    parser.add_argument("--tumor-mask-dir", required=True)
    parser.add_argument("--duct-mask-dir", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    ok, err = run_dataset(
        tumor_dir=Path(args.tumor_mask_dir),
        duct_dir=Path(args.duct_mask_dir),
        out_csv=Path(args.out_csv),
        workers=max(1, int(args.workers)),
    )
    print(f"success\t{ok}")
    print(f"errors\t{err}")


if __name__ == "__main__":
    main()

