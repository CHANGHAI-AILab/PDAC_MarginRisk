from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure, label, map_coordinates
from skimage.morphology import skeletonize


@dataclass(frozen=True)
class CenterlineContactConfig:
    centerline_sample_step_mm: float = 1.0
    orthogonal_plane_spacing_mm: float = 0.5
    orthogonal_plane_radius_mm: float = 12.0
    contact_tolerance_mm: float = 1.5
    near_contact_tolerance_mm: float = 3.0
    contact_angle_bin_deg: float = 5.0
    contact_angle_gap_merge_deg: float = 10.0
    min_contact_angle_deg: float = 5.0
    gap_merge_mm: float = 2.0
    min_valid_plane_count: int = 5


def _spacing_xyz_to_zyx(spacing_xyz_mm: tuple[float, float, float]) -> tuple[float, float, float]:
    sx, sy, sz = spacing_xyz_mm
    return sz, sy, sx


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    lab, num = label(mask, structure=generate_binary_structure(3, 2))
    if num <= 1:
        return mask.astype(bool)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    return lab == int(np.argmax(counts))


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    lab, num = label(mask.astype(bool), structure=generate_binary_structure(3, 2))
    if num == 0:
        return []
    return [lab == idx for idx in range(1, num + 1)]


def _coords_to_phys_zyx(coords_zyx: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> np.ndarray:
    spacing = np.asarray(_spacing_xyz_to_zyx(spacing_xyz_mm), dtype=np.float64)
    return coords_zyx.astype(np.float64) * spacing[None, :]


def _phys_to_vox_zyx(points_zyx_mm: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> np.ndarray:
    spacing = np.asarray(_spacing_xyz_to_zyx(spacing_xyz_mm), dtype=np.float64)
    return points_zyx_mm / spacing[None, :]


def _adjacency_offsets() -> list[tuple[int, int, int]]:
    offsets: list[tuple[int, int, int]] = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                offsets.append((dz, dy, dx))
    return offsets


OFFSETS_26 = _adjacency_offsets()


def _build_skeleton_graph(skeleton: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> tuple[list[tuple[int, int, int]], dict[int, list[tuple[int, float]]]]:
    coords = [tuple(int(v) for v in c) for c in np.argwhere(skeleton)]
    index_of = {coord: idx for idx, coord in enumerate(coords)}
    spacing = np.asarray(_spacing_xyz_to_zyx(spacing_xyz_mm), dtype=np.float64)
    graph: dict[int, list[tuple[int, float]]] = {idx: [] for idx in range(len(coords))}
    for idx, coord in enumerate(coords):
        z, y, x = coord
        for dz, dy, dx in OFFSETS_26:
            nb = (z + dz, y + dy, x + dx)
            j = index_of.get(nb)
            if j is None or j <= idx:
                continue
            dist = float(np.linalg.norm(np.asarray([dz, dy, dx], dtype=np.float64) * spacing))
            graph[idx].append((j, dist))
            graph[j].append((idx, dist))
    return coords, graph


def _dijkstra_farthest(graph: dict[int, list[tuple[int, float]]], start: int) -> tuple[int, dict[int, float], dict[int, int]]:
    dist = {start: 0.0}
    parent = {start: -1}
    heap: list[tuple[float, int]] = [(0.0, start)]
    while heap:
        cur_dist, node = heapq.heappop(heap)
        if cur_dist > dist[node]:
            continue
        for nb, w in graph[node]:
            cand = cur_dist + w
            if cand < dist.get(nb, float("inf")):
                dist[nb] = cand
                parent[nb] = node
                heapq.heappush(heap, (cand, nb))
    far = max(dist, key=dist.get)
    return far, dist, parent


def _longest_path_coords(skeleton: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> np.ndarray:
    coords, graph = _build_skeleton_graph(skeleton, spacing_xyz_mm)
    if not coords:
        raise ValueError("empty_skeleton")
    degrees = {idx: len(neigh) for idx, neigh in graph.items()}
    endpoints = [idx for idx, degree in degrees.items() if degree <= 1]
    start = endpoints[0] if endpoints else 0
    far_a, _, _ = _dijkstra_farthest(graph, start)
    far_b, _, parent = _dijkstra_farthest(graph, far_a)
    path = []
    cur = far_b
    while cur != -1:
        path.append(coords[cur])
        cur = parent.get(cur, -1)
    path.reverse()
    return np.asarray(path, dtype=np.float64)


def _smooth_polyline(points: np.ndarray, window: int = 5) -> np.ndarray:
    if points.shape[0] < 3 or window <= 1:
        return points
    if window == 5:
        base_weights = np.asarray([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    else:
        base_weights = np.ones(int(window), dtype=np.float64)
    half = int(window) // 2
    out = points.copy()
    for i in range(points.shape[0]):
        lo = max(0, i - half)
        hi = min(points.shape[0], i + half + 1)
        weight_lo = half - (i - lo)
        weight_hi = weight_lo + (hi - lo)
        weights = base_weights[weight_lo:weight_hi].astype(np.float64)
        weights = weights / weights.sum()
        out[i] = (points[lo:hi] * weights[:, None]).sum(axis=0)
    return out


def _resample_polyline(points: np.ndarray, step_mm: float) -> np.ndarray:
    if points.shape[0] < 2:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= step_mm:
        return points
    targets = np.arange(0.0, total + step_mm * 0.5, step_mm)
    resampled = np.empty((len(targets), 3), dtype=np.float64)
    for dim in range(3):
        resampled[:, dim] = np.interp(targets, s, points[:, dim])
    return resampled


def extract_centerline_points(
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    sample_step_mm: float = 1.0,
) -> tuple[np.ndarray, dict[str, object]]:
    vessel_main = vessel_mask.astype(bool)
    if not np.any(vessel_main):
        raise ValueError("empty_vessel_mask")
    skeleton = skeletonize(vessel_main)
    if not np.any(skeleton):
        raise ValueError("skeletonize_failed")
    path_vox = _longest_path_coords(skeleton, spacing_xyz_mm)
    if path_vox.shape[0] < 2:
        raise ValueError("centerline_too_short")
    points_mm = _coords_to_phys_zyx(path_vox, spacing_xyz_mm)
    points_mm = _resample_polyline(points_mm, sample_step_mm)
    points_mm = _smooth_polyline(points_mm, window=5)
    qc = {
        "skeleton_voxel_count": int(np.count_nonzero(skeleton)),
        "centerline_point_count": int(points_mm.shape[0]),
    }
    return points_mm, qc


def _run_length_mm(s_arr: np.ndarray, start: int, end: int, sample_step_mm: float) -> float:
    if end < start:
        return 0.0
    if s_arr.size >= 2:
        local_step = float(np.median(np.diff(s_arr)))
    else:
        local_step = float(sample_step_mm)
    return float(s_arr[end] - s_arr[start] + local_step)


def _tangent(points_mm: np.ndarray, idx: int) -> np.ndarray:
    if idx == 0:
        v = points_mm[1] - points_mm[0]
    elif idx == points_mm.shape[0] - 1:
        v = points_mm[-1] - points_mm[-2]
    else:
        v = points_mm[idx + 1] - points_mm[idx - 1]
    n = float(np.linalg.norm(v))
    if n == 0:
        raise ValueError("zero_tangent")
    return v / n


def _plane_basis_from_tangent(tangent_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(tangent_zyx, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(tangent_zyx, ref)
    u_n = float(np.linalg.norm(u))
    if u_n == 0:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u = np.cross(tangent_zyx, ref)
        u_n = float(np.linalg.norm(u))
        if u_n == 0:
            raise ValueError("plane_basis_failed")
    u = u / u_n
    v = np.cross(tangent_zyx, u)
    v = v / float(np.linalg.norm(v))
    return u, v


def _sample_plane(
    mask: np.ndarray,
    center_mm_zyx: np.ndarray,
    tangent_zyx: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    plane_radius_mm: float,
    plane_spacing_mm: float,
) -> np.ndarray:
    u, v = _plane_basis_from_tangent(tangent_zyx)
    axis = np.arange(-plane_radius_mm, plane_radius_mm + plane_spacing_mm * 0.5, plane_spacing_mm, dtype=np.float64)
    gy, gx = np.meshgrid(axis, axis, indexing="ij")
    points = center_mm_zyx[None, None, :] + gy[..., None] * u[None, None, :] + gx[..., None] * v[None, None, :]
    vox = _phys_to_vox_zyx(points.reshape(-1, 3), spacing_xyz_mm).T
    sampled = map_coordinates(mask.astype(np.uint8), vox, order=0, mode="constant", cval=0)
    return sampled.reshape(gy.shape).astype(bool)


def _circular_true_runs(active: np.ndarray) -> list[tuple[int, int]]:
    if active.size == 0 or not np.any(active):
        return []
    if np.all(active):
        return [(0, int(active.size - 1))]
    first_false = int(np.where(~active)[0][0])
    rotated = np.roll(active, -first_false)
    runs: list[tuple[int, int]] = []
    i = 0
    n = len(rotated)
    while i < n:
        if not rotated[i]:
            i += 1
            continue
        start = i
        while i + 1 < n and rotated[i + 1]:
            i += 1
        end = i
        runs.append(((start + first_false) % n, (end + first_false) % n))
        i += 1
    return runs


def _merge_short_circular_gaps(active: np.ndarray, max_gap_bins: int) -> np.ndarray:
    if max_gap_bins <= 0 or active.size == 0 or not np.any(active):
        return active
    merged = active.copy()
    runs = _circular_true_runs(active)
    if len(runs) <= 1:
        return merged
    n = active.size
    for idx, (_, end) in enumerate(runs):
        next_start, _ = runs[(idx + 1) % len(runs)]
        gap = (next_start - end - 1) % n
        if 0 < gap <= max_gap_bins:
            for offset in range(1, gap + 1):
                merged[(end + offset) % n] = True
    return merged


def _contact_angle_metrics_from_points(
    angles_deg: np.ndarray,
    bin_deg: float,
    gap_merge_deg: float = 0.0,
) -> tuple[float, float, int]:
    if angles_deg.size == 0:
        return 0.0, 0.0, 0
    bin_count = max(1, int(round(360.0 / bin_deg)))
    active = np.zeros(bin_count, dtype=bool)
    bins = np.floor(np.mod(angles_deg, 360.0) / bin_deg).astype(int) % bin_count
    active[np.unique(bins)] = True
    max_gap_bins = max(0, int(round(gap_merge_deg / bin_deg)))
    active = _merge_short_circular_gaps(active, max_gap_bins=max_gap_bins)
    runs = _circular_true_runs(active)
    if not runs:
        return 0.0, 0.0, 0
    run_lengths = []
    for start, end in runs:
        if end >= start:
            run_lengths.append(end - start + 1)
        else:
            run_lengths.append((bin_count - start) + end + 1)
    max_span = float(max(run_lengths)) * bin_deg
    total_span = float(np.count_nonzero(active)) * bin_deg
    return min(360.0, max_span), min(360.0, total_span), len(runs)


def _contact_angle_on_plane(
    vessel_2d: np.ndarray,
    tumor_2d: np.ndarray,
    plane_spacing_mm: float,
    contact_tolerance_mm: float,
    contact_angle_bin_deg: float,
    contact_angle_gap_merge_deg: float,
    lower_tolerance_mm: float = 0.0,
) -> tuple[float, float, int]:
    if not np.any(vessel_2d):
        return 0.0, 0.0, 0
    boundary = vessel_2d & ~binary_erosion(vessel_2d, structure=np.ones((3, 3), dtype=bool), border_value=0)
    if not np.any(boundary) or not np.any(tumor_2d):
        return 0.0, 0.0, 0
    dist_tumor = distance_transform_edt(~tumor_2d, sampling=(plane_spacing_mm, plane_spacing_mm))
    if lower_tolerance_mm > 0:
        contact = boundary & (dist_tumor > lower_tolerance_mm) & (dist_tumor <= contact_tolerance_mm)
    else:
        contact = boundary & (dist_tumor <= contact_tolerance_mm)
    if not np.any(contact):
        return 0.0, 0.0, 0
    coords = np.argwhere(contact).astype(np.float64)
    center = np.argwhere(vessel_2d).astype(np.float64).mean(axis=0)
    vec = coords - center[None, :]
    angles = (np.degrees(np.arctan2(vec[:, 0], vec[:, 1])) + 360.0) % 360.0
    return _contact_angle_metrics_from_points(
        angles,
        bin_deg=contact_angle_bin_deg,
        gap_merge_deg=contact_angle_gap_merge_deg,
    )


def _merge_short_gaps(contact: np.ndarray, s_mm: np.ndarray, max_gap_mm: float) -> np.ndarray:
    merged = contact.copy()
    n = len(merged)
    i = 0
    while i < n:
        if merged[i]:
            i += 1
            continue
        start = i
        while i < n and not merged[i]:
            i += 1
        end = i
        if start == 0 or end == n:
            continue
        gap_mm = float(s_mm[end] - s_mm[start - 1])
        if gap_mm <= max_gap_mm:
            merged[start:end] = True
    return merged


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        start = i
        while i + 1 < n and mask[i + 1]:
            i += 1
        runs.append((start, i))
        i += 1
    return runs


def compute_centerline_orthogonal_contact_metrics(
    tumor_mask: np.ndarray,
    vessel_mask: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    config: CenterlineContactConfig | None = None,
) -> dict[str, float | int | str]:
    cfg = config or CenterlineContactConfig()
    result: dict[str, float | int | str] = {
        "centerline_available_flag": 0,
        "centerline_length_mm": float("nan"),
        "centerline_component_count": 0,
        "centerline_component_used_count": 0,
        "centerline_sample_step_mm": cfg.centerline_sample_step_mm,
        "orthogonal_plane_spacing_mm": cfg.orthogonal_plane_spacing_mm,
        "orthogonal_plane_radius_mm": cfg.orthogonal_plane_radius_mm,
        "valid_orthogonal_plane_count": 0,
        "contact_plane_count_centerline": 0,
        "max_angle_centerline_s_mm": float("nan"),
        "contact_focus_count": 0,
        "total_contact_angle_deg": 0.0,
        "contact_angle_focus_count": 0,
        "contact_gap_merge_mm": cfg.gap_merge_mm,
        "near_contact_angle_deg": 0.0,
        "near_contact_axial_length_mm": 0.0,
        "near_contact_total_length_mm": 0.0,
        "angle_measurement_method": "fallback_v1",
        "length_measurement_method": "surface_contact_face_projection_required",
        "centerline_error_message": "",
        "circumferential_contact_angle_deg": float("nan"),
        "axial_contact_length_mm": float("nan"),
        "total_contact_length_mm": float("nan"),
    }
    vessel = vessel_mask.astype(bool)
    tumor = tumor_mask.astype(bool)
    if not np.any(vessel):
        result["centerline_error_message"] = "empty_vessel_mask"
        return result
    try:
        components = _connected_components(vessel)
        if not components:
            raise ValueError("empty_vessel_mask")
        result["centerline_component_count"] = int(len(components))

        total_centerline_length_mm = 0.0
        total_valid_planes = 0
        total_contact_planes = 0
        total_contact_focus_count = 0
        max_angle = 0.0
        max_angle_s_mm = float("nan")
        max_total_angle = 0.0
        max_angle_focus_count = 0
        max_near_angle = 0.0
        used_component_count = 0

        for component in components:
            try:
                points_mm = extract_centerline_points(component, spacing_xyz_mm, sample_step_mm=cfg.centerline_sample_step_mm)[0]
            except Exception:
                continue

            seg = np.linalg.norm(np.diff(points_mm, axis=0), axis=1)
            s_mm = np.concatenate([[0.0], np.cumsum(seg)])
            total_centerline_length_mm += float(s_mm[-1])

            dist_inside = distance_transform_edt(component, sampling=_spacing_xyz_to_zyx(spacing_xyz_mm))
            angles: list[float] = []
            total_angles: list[float] = []
            angle_focus_counts: list[int] = []
            s_valid: list[float] = []
            contact_count = 0
            near_angles: list[float] = []
            s_valid_near: list[float] = []

            for idx, point_mm in enumerate(points_mm):
                tangent = _tangent(points_mm, idx)
                center_vox = _phys_to_vox_zyx(point_mm[None, :], spacing_xyz_mm)[0]
                nearest_vox = np.clip(np.round(center_vox).astype(int), 0, np.asarray(component.shape) - 1)
                local_radius = float(dist_inside[tuple(nearest_vox)])
                plane_radius = max(cfg.orthogonal_plane_radius_mm, 2.5 * max(local_radius, 1.0))
                vessel_2d = _sample_plane(component, point_mm, tangent, spacing_xyz_mm, plane_radius, cfg.orthogonal_plane_spacing_mm)
                if not np.any(vessel_2d):
                    continue
                tumor_2d = _sample_plane(tumor, point_mm, tangent, spacing_xyz_mm, plane_radius, cfg.orthogonal_plane_spacing_mm)
                angle, total_angle, angle_focus_count = _contact_angle_on_plane(
                    vessel_2d,
                    tumor_2d,
                    cfg.orthogonal_plane_spacing_mm,
                    cfg.contact_tolerance_mm,
                    cfg.contact_angle_bin_deg,
                    cfg.contact_angle_gap_merge_deg,
                )
                near_angle, _, _ = _contact_angle_on_plane(
                    vessel_2d,
                    tumor_2d,
                    cfg.orthogonal_plane_spacing_mm,
                    cfg.near_contact_tolerance_mm,
                    cfg.contact_angle_bin_deg,
                    cfg.contact_angle_gap_merge_deg,
                    lower_tolerance_mm=cfg.contact_tolerance_mm,
                )
                angles.append(angle)
                total_angles.append(total_angle)
                angle_focus_counts.append(angle_focus_count)
                s_valid.append(float(s_mm[idx]))
                if angle >= cfg.min_contact_angle_deg:
                    contact_count += 1
                near_angles.append(near_angle)
                s_valid_near.append(float(s_mm[idx]))

            if len(angles) < cfg.min_valid_plane_count:
                continue

            used_component_count += 1
            total_valid_planes += int(len(angles))
            total_contact_planes += int(contact_count)

            angles_arr = np.asarray(angles, dtype=np.float64)
            s_arr = np.asarray(s_valid, dtype=np.float64)
            contact = angles_arr >= cfg.min_contact_angle_deg
            merged = _merge_short_gaps(contact, s_arr, cfg.gap_merge_mm)
            runs = _true_runs(merged)
            lengths = [_run_length_mm(s_arr, start, end, cfg.centerline_sample_step_mm) for start, end in runs]

            near_angles_arr = np.asarray(near_angles, dtype=np.float64)
            s_near_arr = np.asarray(s_valid_near, dtype=np.float64)
            near_contact = near_angles_arr >= cfg.min_contact_angle_deg
            near_merged = _merge_short_gaps(near_contact, s_near_arr, cfg.gap_merge_mm)
            near_runs = _true_runs(near_merged)

            total_contact_focus_count += int(len(lengths))

            max_angle_idx = int(np.argmax(angles_arr))
            component_max_angle = float(angles_arr[max_angle_idx]) if angles_arr.size else 0.0
            if component_max_angle > max_angle:
                max_angle = component_max_angle
                max_angle_s_mm = float(s_arr[max_angle_idx])
                max_total_angle = float(total_angles[max_angle_idx]) if total_angles else 0.0
                max_angle_focus_count = int(angle_focus_counts[max_angle_idx]) if angle_focus_counts else 0
            max_near_angle = max(max_near_angle, float(near_angles_arr.max(initial=0.0)))

        if used_component_count == 0:
            raise ValueError("too_few_valid_planes")

        result["centerline_available_flag"] = 1
        result["centerline_length_mm"] = float(total_centerline_length_mm)
        result["centerline_component_used_count"] = int(used_component_count)
        result["valid_orthogonal_plane_count"] = int(total_valid_planes)
        result["contact_plane_count_centerline"] = int(total_contact_planes)
        result["circumferential_contact_angle_deg"] = float(max_angle)
        result["max_angle_centerline_s_mm"] = float(max_angle_s_mm)
        result["contact_focus_count"] = int(total_contact_focus_count)
        result["total_contact_angle_deg"] = float(max_total_angle)
        result["contact_angle_focus_count"] = int(max_angle_focus_count)
        result["axial_contact_length_mm"] = 0.0
        result["total_contact_length_mm"] = 0.0
        result["near_contact_angle_deg"] = float(max_near_angle)
        result["near_contact_axial_length_mm"] = 0.0
        result["near_contact_total_length_mm"] = 0.0
        result["angle_measurement_method"] = "centerline_orthogonal"
        result["length_measurement_method"] = "surface_contact_face_projection_required"
        return result
    except Exception as exc:
        result["centerline_error_message"] = f"{type(exc).__name__}: {exc}"
        return result
