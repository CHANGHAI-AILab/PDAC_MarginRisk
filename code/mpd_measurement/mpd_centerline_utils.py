from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import networkx as nx
import numpy as np
from scipy import ndimage
from skimage import morphology


@dataclass
class MainDuctEstimate:
    main_duct_mpd_max_mm: float
    main_duct_mpd_p95_mm: float
    main_duct_mpd_p90_mm: float
    main_path_length_mm: float
    component_count: int
    chosen_component_voxels: int
    chosen_component_index: int
    path_node_count: int
    endpoint_a: tuple[int, int, int]
    endpoint_b: tuple[int, int, int]
    fallback_mode: str


def _build_skeleton_graph(skeleton: np.ndarray, spacing_xyz: tuple[float, float, float]) -> nx.Graph:
    graph = nx.Graph()
    points = np.argwhere(skeleton)
    point_set = {tuple(int(v) for v in p) for p in points}
    neighbor_offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    for p in point_set:
        graph.add_node(p)
    for x, y, z in point_set:
        for dx, dy, dz in neighbor_offsets:
            q = (x + dx, y + dy, z + dz)
            if q not in point_set:
                continue
            weight = float(np.sqrt((dx * spacing_xyz[0]) ** 2 + (dy * spacing_xyz[1]) ** 2 + (dz * spacing_xyz[2]) ** 2))
            graph.add_edge((x, y, z), q, weight=weight)
    return graph


def _choose_component(mask: np.ndarray, spacing_xyz: tuple[float, float, float]) -> tuple[np.ndarray, int, int]:
    labeled, count = ndimage.label(mask)
    if count == 0:
        raise ValueError("empty mask")
    best_index = 1
    best_score = None
    best_component = None
    for idx in range(1, count + 1):
        component = labeled == idx
        coords = np.argwhere(component)
        spans = (coords.max(axis=0) - coords.min(axis=0) + 1) * np.array(spacing_xyz)
        score = float(np.max(spans)) + 0.001 * int(np.count_nonzero(component))
        if best_score is None or score > best_score:
            best_score = score
            best_index = idx
            best_component = component
    assert best_component is not None
    return best_component, count, best_index


def estimate_main_duct_mpd_max(mask: np.ndarray, spacing_xyz: tuple[float, float, float]) -> dict | None:
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return None

    component, component_count, component_index = _choose_component(mask, spacing_xyz)
    chosen_component_voxels = int(np.count_nonzero(component))
    skeleton = morphology.skeletonize(component)
    if not np.any(skeleton):
        return None

    graph = _build_skeleton_graph(skeleton, spacing_xyz)
    if graph.number_of_nodes() == 0:
        return None
    edt = ndimage.distance_transform_edt(component, sampling=spacing_xyz)
    if graph.number_of_nodes() == 1:
        node = next(iter(graph.nodes()))
        result = MainDuctEstimate(
            main_duct_mpd_max_mm=float(2.0 * edt[node]),
            main_duct_mpd_p95_mm=float(2.0 * edt[node]),
            main_duct_mpd_p90_mm=float(2.0 * edt[node]),
            main_path_length_mm=0.0,
            component_count=component_count,
            chosen_component_voxels=chosen_component_voxels,
            chosen_component_index=component_index,
            path_node_count=1,
            endpoint_a=tuple(int(v) for v in node),
            endpoint_b=tuple(int(v) for v in node),
            fallback_mode="single_node_skeleton",
        )
        return result.__dict__

    endpoints = [node for node, degree in graph.degree() if degree <= 1]
    if len(endpoints) < 2:
        endpoints = list(graph.nodes())
    if len(endpoints) < 2:
        node = endpoints[0]
        result = MainDuctEstimate(
            main_duct_mpd_max_mm=float(2.0 * edt[node]),
            main_duct_mpd_p95_mm=float(2.0 * edt[node]),
            main_duct_mpd_p90_mm=float(2.0 * edt[node]),
            main_path_length_mm=0.0,
            component_count=component_count,
            chosen_component_voxels=chosen_component_voxels,
            chosen_component_index=component_index,
            path_node_count=1,
            endpoint_a=tuple(int(v) for v in node),
            endpoint_b=tuple(int(v) for v in node),
            fallback_mode="degenerate_endpoint_set",
        )
        return result.__dict__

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
        return None

    path = nx.shortest_path(graph, source=best_pair[0], target=best_pair[1], weight="weight")
    path_length_mm = float(nx.path_weight(graph, path, weight="weight")) if len(path) > 1 else 0.0

    diameters = [float(2.0 * edt[p]) for p in path]
    if not diameters:
        return None
    diam_arr = np.array(diameters, dtype=float)

    result = MainDuctEstimate(
        main_duct_mpd_max_mm=float(np.max(diam_arr)),
        main_duct_mpd_p95_mm=float(np.percentile(diam_arr, 95)),
        main_duct_mpd_p90_mm=float(np.percentile(diam_arr, 90)),
        main_path_length_mm=path_length_mm,
        component_count=component_count,
        chosen_component_voxels=chosen_component_voxels,
        chosen_component_index=component_index,
        path_node_count=len(path),
        endpoint_a=tuple(int(v) for v in best_pair[0]),
        endpoint_b=tuple(int(v) for v in best_pair[1]),
        fallback_mode="main_path",
    )
    return result.__dict__
