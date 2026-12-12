"""从前景像素构建八邻域图并识别结构点，坐标均为 (x, y)。"""

import numpy as np


def build_graph(pixel_coords):
    pixel_set = set(map(tuple, pixel_coords))
    graph = {}
    for x, y in pixel_coords:
        graph[(x, y)] = [
            (nx, ny) for dx, dy in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
            if (nx := x + dx, ny := y + dy) in pixel_set
        ]
    return graph


def graph_from_skeleton(skeleon):
    foreground = skeleon > 0
    if foreground.ndim == 3:
        foreground = foreground.any(axis=2)
    rows, columns = np.nonzero(foreground)
    return build_graph(list(zip(columns, rows)))


def find_structural_points(graph):
    junctions = set()
    endpoints = set()
    for point, neighbors in graph.items():
        neighbor_set = set(neighbors)
        # 论文公式 N = T - W/2。向右、向下检查使每对四邻接像素只计一次。
        adjacent_pairs = sum(
            (x + dx, y + dy) in neighbor_set
            for x, y in neighbors
            for dx, dy in ((1, 0), (0, 1))
        )
        branch_count = len(neighbors) - adjacent_pairs
        if branch_count == 1:
            endpoints.add(point)
        elif branch_count > 2:
            junctions.add(point)
    return junctions, endpoints


def filter_junctions(cros_point):
    removepoint = []
    for cros in cros_point:
        if cros in removepoint:
            continue
        x, y = cros
        for dx, dy in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
            if (x + dx, y + dy) in cros_point:
                removepoint.append((x + dx, y + dy))

    for repoint in removepoint:
        if repoint in cros_point:
            cros_point.remove(repoint)
    return cros_point


def build_topology(skeleon):
    graph = graph_from_skeleton(skeleon)
    crospoint, breapoint = find_structural_points(graph)
    crospoint = tuple(filter_junctions(crospoint))
    breapoint = tuple(breapoint)

    return graph,crospoint,breapoint
