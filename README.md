# PDAC CT Feature Extraction

This repository contains Python code for extracting CT mask-derived features for pancreatic ductal adenocarcinoma (PDAC) analysis.

The code works with aligned NIfTI masks and currently covers:

- tumor-vessel interface and vascular deformation features
- tumor burden and morphology features
- main pancreatic duct measurement utilities

No patient imaging data or patient-level analysis tables are included.

## Repository Layout

```text
.
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- code/
|   |-- vascular_deformation/
|   |-- tumor_burden/
|   `-- mpd_measurement/
```

## Vascular Deformation

`code/vascular_deformation` extracts vessel-level features from binary tumor masks and vessel masks with matched geometry.

Main outputs:

- `vessel_level_crf_v1.csv`
- `vessel_patient_level_summary_v1.csv`

Implemented feature families include:

- tumor-vessel surface distance and contact status
- mesh-face contact surface area and centerline-projected contact length
- local vessel surface involvement ratio with contact-centered surface segmentation
- centerline-orthogonal deformation measurements
- diameter loss, indentation depth, axis distortion, kink angle, teardrop concavity, and wall irregularity ratio
- component-based deformation grade fields

Expected inputs:

- binary tumor masks in NIfTI format (`.nii.gz`)
- multilabel vessel masks with matched file names and image geometry
- optional binary SMV masks for feature extraction from the SMV and the derived portal vein–superior mesenteric vein junction region

Bundled vessel label map:

```text
2  PV
3  SMA
9  CA
10 CHA
```

Run vessel feature extraction:

```bash
cd code/vascular_deformation
python build_vessel_level_crf_v1.py \
  --tumor-mask-dir /path/to/tumor_masks \
  --vessel-mask-dir /path/to/vessel_masks \
  --smv-mask-dir /path/to/smv_masks \
  --out-dir /path/to/output \
  --workers 4
```

Run surface-ratio-only extraction:

```bash
cd code/vascular_deformation
python compute_vessel_surface_ratio_only.py \
  --tumor-mask-dir /path/to/tumor_masks \
  --vessel-mask-dir /path/to/vessel_masks \
  --smv-mask-dir /path/to/smv_masks \
  --out-csv /path/to/output/vessel_surface_ratio.csv \
  --workers 4
```

## Tumor Burden

`code/tumor_burden` extracts tumor burden and morphology features from tumor masks, with optional pancreas and main pancreatic duct support labels.

Run tumor burden extraction:

```bash
cd code/tumor_burden
python tumor_burden_v2_runner.py \
  --tumor-mask-dir /path/to/tumor_masks \
  --image-mask-dir /path/to/image_masks \
  --out-dir /path/to/output \
  --workers 4
```

## Main Pancreatic Duct

`code/mpd_measurement` contains utilities for main pancreatic duct measurement and duct-minus-tumor maximum diameter extraction.

Run MPD measurement:

```bash
cd code/mpd_measurement
python mpd_minus_tumor_mpdmax.py \
  --tumor-mask-dir /path/to/tumor_masks \
  --duct-mask-dir /path/to/duct_masks \
  --out-csv /path/to/output/duct_minus_tumor_mpdmax.csv \
  --workers 4
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Tests

```bash
python -m pytest code/vascular_deformation/tests -q
```

## License

This project is released under the MIT License. See `LICENSE`.
