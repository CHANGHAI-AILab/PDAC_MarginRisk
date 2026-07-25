from __future__ import annotations

import argparse
import os
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np

from primary_tumor_burden_utils import PrimaryTumorBurdenConfig, extract_primary_tumor_burden_features


def iter_mask_files(mask_dir: Path) -> list[Path]:
    return sorted(mask_dir.glob("*.nii.gz"))


def read_mask_and_spacing(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    zooms = img.header.get_zooms()[:3]
    return data > 0, (float(zooms[0]), float(zooms[1]), float(zooms[2]))


def extract_case_features(path: Path, keep_largest: bool) -> dict:
    cfg = PrimaryTumorBurdenConfig(keep_largest_component=keep_largest)
    mask, spacing = read_mask_and_spacing(path)
    features = extract_primary_tumor_burden_features(mask, spacing, config=cfg)
    row = {
        "file_name": path.name,
        "case_id": path.name.replace(".nii.gz", ""),
    }
    row.update(features)
    return row


def _extract_case_features_star(args: tuple[Path, bool]) -> dict:
    path, keep_largest = args
    return extract_case_features(path, keep_largest=keep_largest)


def write_rows_streaming(rows, out_csv: Path) -> int:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    row_iter = iter(rows)
    try:
        first_row = next(row_iter)
    except StopIteration:
        return 0

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(first_row.keys()))
        writer.writeheader()
        writer.writerow(first_row)
        f.flush()

        count = 1
        for row in row_iter:
            writer.writerow(row)
            f.flush()
            count += 1
    return count


def append_row(out_csv: Path, row: dict) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = out_csv.exists() and out_csv.stat().st_size > 0
    with out_csv.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def process_cases_streaming(
    mask_dir: Path,
    out_csv: Path,
    error_csv: Path,
    keep_largest: bool,
    workers: int = 1,
) -> dict[str, int]:
    files = iter_mask_files(mask_dir)
    if not files:
        raise SystemExit(f"No .nii.gz files found under {mask_dir}")

    for path in [out_csv, error_csv]:
        if path.exists():
            path.unlink()

    success_count = 0
    error_count = 0

    if workers <= 1:
        for path in files:
            try:
                row = extract_case_features(path, keep_largest=keep_largest)
            except Exception as exc:
                append_row(
                    error_csv,
                    {
                        "file_name": path.name,
                        "case_id": path.name.replace(".nii.gz", ""),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    },
                )
                error_count += 1
                continue
            append_row(out_csv, row)
            success_count += 1
        return {"success_count": success_count, "error_count": error_count}

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_path = {
            executor.submit(_extract_case_features_star, (path, keep_largest)): path for path in files
        }
        for future in as_completed(future_to_path):
            path = future_to_path[future]
            try:
                row = future.result()
            except Exception as exc:
                append_row(
                    error_csv,
                    {
                        "file_name": path.name,
                        "case_id": path.name.replace(".nii.gz", ""),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    },
                )
                error_count += 1
                continue
            append_row(out_csv, row)
            success_count += 1

    return {"success_count": success_count, "error_count": error_count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract primary tumor burden features from tumor masks.")
    parser.add_argument("--mask-dir", required=True, help="Directory containing tumor mask .nii.gz files")
    parser.add_argument("--out-csv", required=True, help="Output CSV path")
    parser.add_argument("--error-csv", help="Output CSV path for per-case failures")
    parser.add_argument("--keep-largest", action="store_true", help="Keep only largest connected component")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    args = parser.parse_args()

    mask_dir = Path(args.mask_dir)
    out_csv = Path(args.out_csv)
    error_csv = Path(args.error_csv) if args.error_csv else out_csv.with_name(f"{out_csv.stem}_errors.csv")
    workers = max(1, int(args.workers))
    summary = process_cases_streaming(mask_dir, out_csv, error_csv, keep_largest=args.keep_largest, workers=workers)
    print(out_csv)
    print(error_csv)
    print(f"cases\t{summary['success_count']}")
    print(f"errors\t{summary['error_count']}")
    print(f"workers\t{workers}")


if __name__ == "__main__":
    main()
