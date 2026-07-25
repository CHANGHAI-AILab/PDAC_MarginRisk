from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
from scipy import ndimage
from skimage import morphology

from mpd_centerline_utils import _build_skeleton_graph


def _ball_radius_in_voxels(radius_mm: float, spacing_xyz: tuple[float, float, float]) -> int:
    min_spacing = max(1e-6, float(min(spacing_xyz)))
    return max(1, int(round(radius_mm / min_spacing)))


def _longest_path_and_length(
    skeleton_mask: np.ndarray,
    spacing_xyz: tuple[float, float, float],
) -> tuple[list[tuple[int, int, int]], float]:
    graph = _build_skeleton_graph(skeleton_mask, spacing_xyz)
    if graph.number_of_nodes() == 0:
        return [], 0.0
    if graph.number_of_nodes() == 1:
        node = next(iter(graph.nodes()))
        return [tuple(int(v) for v in node)], 0.0

    endpoints = [node for node, degree in graph.degree() if degree <= 1]
    if len(endpoints) < 2:
        endpoints = list(graph.nodes())
    if len(endpoints) < 2:
        node = next(iter(graph.nodes()))
        return [tuple(int(v) for v in node)], 0.0

    best_pair = None
    best_distance = None
    for a, b in combinations(endpoints, 2):
        dist = float(
            np.sqrt(
                ((a[0] - b[0]) * spacing_xyz[0]) ** 2
                + ((a[1] - b[1]) * spacing_xyz[1]) ** 2
                + ((a[2] - b[2]) * spacing_xyz[2]) ** 2
            )
        )
        if best_distance is None or dist > best_distance:
            best_distance = dist
            best_pair = (a, b)
    if best_pair is None:
        return [], 0.0
    path = nx.shortest_path(graph, source=best_pair[0], target=best_pair[1], weight="weight")
    path_length_mm = float(nx.path_weight(graph, path, weight="weight")) if len(path) > 1 else 0.0
    return [tuple(int(v) for v in p) for p in path], path_length_mm


def _component_metrics(
    component_mask: np.ndarray,
    tumor_mask: np.ndarray,
    spacing_xyz: tuple[float, float, float],
) -> dict:
    voxels = int(np.count_nonzero(component_mask))
    overlap_voxels = int(np.count_nonzero(component_mask & tumor_mask))
    overlap_ratio = overlap_voxels / voxels if voxels else 0.0
    skeleton = morphology.skeletonize(component_mask)
    path, path_length_mm = _longest_path_and_length(skeleton, spacing_xyz)
    path_nodes = len(path)
    edt = ndimage.distance_transform_edt(component_mask, sampling=spacing_xyz)
    path_diams = [float(2.0 * edt[p]) for p in path] if path else []
    max_diam = max(path_diams) if path_diams else None
    p98_diam = float(np.percentile(path_diams, 98)) if path_diams else None
    voxels_per_mm = voxels / max(path_length_mm, 1.0)
    score = path_length_mm - 8.0 * overlap_ratio - 0.25 * max(0.0, voxels_per_mm - 6.0)
    return {
        "voxels": voxels,
        "overlap_voxels": overlap_voxels,
        "overlap_ratio": overlap_ratio,
        "path": path,
        "path_nodes": path_nodes,
        "path_length_mm": path_length_mm,
        "path_diams": path_diams,
        "max_diam": max_diam,
        "p98_diam": p98_diam,
        "voxels_per_mm": voxels_per_mm,
        "score": score,
    }


def _edt_max_mm(mask: np.ndarray, spacing_xyz: tuple[float, float, float]) -> float | None:
    if not np.any(mask):
        return None
    return float(2.0 * np.max(ndimage.distance_transform_edt(mask, sampling=spacing_xyz)))


def _build_candidate_masks(
    duct_mask: np.ndarray,
    pancreas_mask: np.ndarray,
    tumor_mask: np.ndarray,
    spacing_xyz: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    inside_pancreas = duct_mask & pancreas_mask
    dilate_1 = ndimage.binary_dilation(tumor_mask, structure=morphology.ball(_ball_radius_in_voxels(1.0, spacing_xyz)))
    dilate_2 = ndimage.binary_dilation(tumor_mask, structure=morphology.ball(_ball_radius_in_voxels(2.0, spacing_xyz)))
    return {
        "pancreas_only": inside_pancreas,
        "remove_true_tumor": inside_pancreas & (~tumor_mask),
        "remove_dilate_1mm": inside_pancreas & (~dilate_1),
        "remove_dilate_2mm": inside_pancreas & (~dilate_2),
    }


def _collect_candidates(
    constrained: np.ndarray,
    tumor_mask: np.ndarray,
    spacing_xyz: tuple[float, float, float],
) -> list[dict]:
    labeled, count = ndimage.label(constrained)
    if count == 0:
        return []
    candidates = []
    for idx in range(1, count + 1):
        component = labeled == idx
        metrics = _component_metrics(component, tumor_mask, spacing_xyz)
        if metrics["path_nodes"] == 0:
            continue
        metrics["component_index"] = idx
        metrics["mask"] = component
        candidates.append(metrics)
    return candidates


def _select_consensus_candidate(
    remove_true_candidates: list[dict],
    raw_mpd_max_mm: float,
    best_tubular: dict,
    remove_true_tumor_mpd: float | None,
) -> tuple[dict, str, list[str]] | None:
    if remove_true_tumor_mpd is None:
        return None
    if best_tubular["max_diam"] is None:
        return None
    if remove_true_tumor_mpd < 0.90 * raw_mpd_max_mm:
        return None
    if best_tubular["max_diam"] >= 0.60 * raw_mpd_max_mm:
        return None
    if best_tubular["path_nodes"] > 5:
        return None
    plausible = [
        c
        for c in remove_true_candidates
        if c["max_diam"] is not None
        and c["max_diam"] >= 0.90 * remove_true_tumor_mpd
        and c["path_nodes"] >= 2
    ]
    if not plausible:
        return None
    best = max(plausible, key=lambda x: (x["max_diam"], x["path_length_mm"]))
    return best, "prefer_remove_true_tumor_consensus", ["consensus_non_tumor_candidate_guard"]


def _select_best_candidate(
    candidates: list[dict],
    raw_mpd_max_mm: float,
) -> tuple[dict, dict, str, list[str]]:
    qc_reason: list[str] = []
    best_tubular = max(candidates, key=lambda x: x["score"])

    marked_dilation_candidates = [
        c
        for c in candidates
        if c["max_diam"] is not None
        and c["max_diam"] >= max(10.0, 0.70 * raw_mpd_max_mm)
        and c["path_length_mm"] >= 20.0
        and c["path_nodes"] >= 8
    ]

    if (
        marked_dilation_candidates
        and best_tubular["max_diam"] is not None
        and best_tubular["max_diam"] < 0.70 * raw_mpd_max_mm
    ):
        qc_reason.append("marked_dilation_overcleaning_guard")
        best_marked = max(marked_dilation_candidates, key=lambda x: (x["max_diam"], x["path_length_mm"]))
        return best_marked, best_tubular, "marked_dilation_guardrail", qc_reason

    return best_tubular, best_tubular, "best_tubular_score", qc_reason


def estimate_constrained_main_duct_mpd_max(
    image_mask: np.ndarray,
    tumor_mask: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    tumor_dilate_mm: float = 2.0,
) -> dict | None:
    image_mask = np.asarray(image_mask)
    tumor_mask = np.asarray(tumor_mask) > 0

    duct_mask = image_mask == 1
    pancreas_mask = (image_mask == 1) | (image_mask == 2)
    if not np.any(duct_mask):
        return None
    raw_mpd_max_mm = _edt_max_mm(duct_mask, spacing_xyz)
    assert raw_mpd_max_mm is not None

    candidate_masks = _build_candidate_masks(duct_mask, pancreas_mask, tumor_mask, spacing_xyz)
    constrained = candidate_masks.get(f"remove_dilate_{int(tumor_dilate_mm)}mm", candidate_masks["remove_dilate_2mm"])

    qc_reason: list[str] = []
    if np.any(duct_mask & tumor_mask):
        qc_reason.append("tumor_overlap")
    if not np.any(constrained):
        constrained = candidate_masks["remove_true_tumor"]
        qc_reason.append("fallback_remove_only_true_tumor")
    if not np.any(constrained):
        constrained = candidate_masks["pancreas_only"].copy()
        qc_reason.append("fallback_keep_original_duct")

    candidates = _collect_candidates(constrained, tumor_mask, spacing_xyz)
    if not candidates:
        return None

    remove_true_tumor_mpd = _edt_max_mm(candidate_masks["remove_true_tumor"], spacing_xyz)
    remove_true_candidates = _collect_candidates(candidate_masks["remove_true_tumor"], tumor_mask, spacing_xyz)

    best, best_tubular, strategy, selection_qc = _select_best_candidate(candidates, raw_mpd_max_mm)
    consensus_pick = _select_consensus_candidate(
        remove_true_candidates=remove_true_candidates,
        raw_mpd_max_mm=raw_mpd_max_mm,
        best_tubular=best_tubular,
        remove_true_tumor_mpd=remove_true_tumor_mpd,
    )
    if strategy == "best_tubular_score" and consensus_pick is not None:
        best, strategy, consensus_qc = consensus_pick
        qc_reason.extend(consensus_qc)
    qc_reason.extend(selection_qc)
    final_value = best["max_diam"]
    if best["path_nodes"] <= 5:
        qc_reason.append("short_path")
    if len(candidates) > 1:
        qc_reason.append("multi_component")
    if best["voxels_per_mm"] > 10.0:
        qc_reason.append("bulky_component")
    if best["overlap_ratio"] > 0:
        qc_reason.append("selected_component_touches_tumor")
    remove_dilate_1mm_mpd = _edt_max_mm(candidate_masks["remove_dilate_1mm"], spacing_xyz)
    remove_dilate_2mm_mpd = _edt_max_mm(candidate_masks["remove_dilate_2mm"], spacing_xyz)
    if (
        remove_true_tumor_mpd is not None
        and remove_dilate_2mm_mpd is not None
        and remove_true_tumor_mpd >= 0.8 * raw_mpd_max_mm
        and remove_dilate_2mm_mpd <= 0.6 * raw_mpd_max_mm
    ):
        qc_reason.append("tumor_margin_sensitive_drop")

    return {
        "raw_duct_voxels": int(np.count_nonzero(duct_mask)),
        "constrained_duct_voxels": int(np.count_nonzero(constrained)),
        "candidate_component_count": len(candidates),
        "selected_component_index": best["component_index"],
        "selected_component_voxels": best["voxels"],
        "selected_path_nodes": best["path_nodes"],
        "selected_path_length_mm": float(best["path_length_mm"]),
        "selected_component_strategy": strategy,
        "raw_overlap_voxels": int(np.count_nonzero(duct_mask & tumor_mask)),
        "selected_overlap_ratio": float(best["overlap_ratio"]),
        "raw_mpd_max_mm": raw_mpd_max_mm,
        "pancreas_only_mpd_mm": _edt_max_mm(candidate_masks["pancreas_only"], spacing_xyz),
        "remove_true_tumor_mpd_mm": remove_true_tumor_mpd,
        "remove_dilate_1mm_mpd_mm": remove_dilate_1mm_mpd,
        "remove_dilate_2mm_mpd_mm": remove_dilate_2mm_mpd,
        "best_tubular_score_mpd_mm": None if best_tubular["max_diam"] is None else float(best_tubular["max_diam"]),
        "marked_dilation_guardrail_mpd_mm": None if strategy != "marked_dilation_guardrail" else float(final_value),
        "centerline_p98_mm": None if best["p98_diam"] is None else float(best["p98_diam"]),
        "final_mpd_max_mm": None if final_value is None else float(final_value),
        "qc_flag": "yes" if qc_reason else "no",
        "qc_reason": "|".join(dict.fromkeys(qc_reason)) if qc_reason else "ok",
    }
