"""清理细化骨架，依次修复断点、剪除短枝并连接拐点。"""

import math

import cv2
import numpy as np
from scipy.spatial import KDTree
from skimage.measure import label, regionprops

from ..algorithms.topology import build_topology
from ..algorithms.tracing import find_vertices, trace_endpoint_paths, trace_junction_branches
from ..preprocessing.morphology import preprocess
from .boundaries import close_cell_boundaries
from .guidance import connect_endpoints, connect_proposals, connect_to_branches, fluorescence_response
from .spurs import unsupported_spur


def clear_skeleton(skeleton):
    """原地去除小连通域和实际图像边界。"""
    labels = label(skeleton, connectivity=2)
    for region in regionprops(labels):
        if region.area < 15:
            rows, columns = region.coords.T
            skeleton[rows, columns] = 0

    skeleton[[0, -1], :] = 0
    skeleton[:, [0, -1]] = 0
    return skeleton


def nefind_path(start, target, graph):
    """逐像素朝目标推进，遇到已有骨架即停止。"""
    path = []
    current = start
    while current != target:
        x, y = current
        dx = int(target[0] > x) - int(target[0] < x)
        dy = int(target[1] > y) - int(target[1] < y)
        next_point = (x + dx, y + dy)
        if next_point in graph:
            break
        graph[current].append(next_point)
        graph[next_point] = [current]
        path.append(next_point)
        current = next_point
    return path


def calculate_line_lengths(line1, line2):

    def distance(p1, p2):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    length1 = distance(line1[0], line1[1])
    length2 = distance(line2[0], line2[1])

    return length1, length2


def calculate_angle(line1, line2):
    vector1 = np.array(line1[1]) - np.array(line1[0])
    vector2 = np.array(line2[1]) - np.array(line2[0])

    dot_product = np.dot(vector1, vector2)

    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)
    if magnitude1 == 0 or magnitude2 == 0:
        return 0
    cos_theta = max(min(dot_product / (magnitude1 * magnitude2), 1.0), -1.0)
    angle = np.arccos(cos_theta)
    return angle


def _match_endpoints(lines, candidates):
    matches = {}
    if len(candidates) < 2:
        return matches
    tree = KDTree(candidates)
    for line in lines:
        start, end = line['start'], line['end']
        distances, indices = tree.query(start, k=min(3, len(candidates)))
        # 保留原规则，先限制距端点最近的其他候选点。
        if distances[1] >= 100:
            continue
        direction = (end, start)
        for index in indices:
            candidate = candidates[index]
            if candidate == end or candidate == start:
                continue
            extension = (end, candidate)
            angle = np.degrees(calculate_angle(direction, extension))
            length, extension_length = calculate_line_lengths(direction, extension)
            if angle < 15 and length < extension_length:
                matches[start] = candidate
                break
    return matches


def _match_corners(corners, candidates):
    matches = {}
    if not candidates:
        return matches
    tree = KDTree(candidates)
    for corner in reversed(corners):
        segment = corners[corner]
        _, indices = tree.query(corner, k=min(4, len(candidates)))
        for index in np.atleast_1d(indices):
            candidate = candidates[index]
            if candidate == corner or corners.get(candidate) == segment:
                continue
            start, end = segment
            connection = (corner, candidate)
            angle1 = np.degrees(calculate_angle((corner, start), connection))
            angle2 = np.degrees(calculate_angle((corner, end), connection))
            if angle1 >= 90 and angle2 >= 90:
                matches[corner] = candidate
                break
    return matches


def _apply_connections(skeleton, graph, matches):
    visited = set()
    changed = False
    for start, target in matches.items():
        if start in visited or target in visited:
            continue
        visited.update((start, target))
        path = nefind_path(start, target, graph)
        for x, y in path:
            skeleton[y, x] = 255
        changed = changed or bool(path)
    return changed


def _connect_matches(skeleton, graph, matches, paths, response):
    if response is None:
        return _apply_connections(skeleton, graph, matches)
    return connect_proposals(skeleton, response, matches, paths)


def repair_breaks(breapoint, crospoint, graph, skeleon, lineinformation, response=None, deferred=()):
    first_endpoints = tuple(set(breapoint))
    lineinformation.extend(trace_endpoint_paths(graph, crospoint, first_endpoints))
    lines = lineinformation
    while True:
        available = [p for p in breapoint if p not in deferred]
        active = [line for line in lines if line['start'] not in deferred]
        if not _connect_matches(skeleon, graph, _match_endpoints(active, available), lines, response):
            break
        graph, crospoint, breapoint = build_topology(skeleon)
        lines = trace_endpoint_paths(graph, crospoint, breapoint)


def _prune_junction_branches(skeleton, lines, minimum_points):
    for line in lines:
        path = line['path']
        if len(path) < minimum_points:
            for x, y in path:
                skeleton[y, x] = 0


def _prune_spurs(skeleton, graph, junctions, endpoints, minimum_points, response=None, widths=None, removed=None):
    """从短末梢向交叉点逐像素剪除，保留交叉点和交叉点之间的连接。"""
    protected = set(junctions)
    for line in trace_endpoint_paths(graph, junctions, endpoints):
        path = line['path']
        if line['end'] not in protected:
            continue
        if response is None and len(path) >= minimum_points:
            continue
        if response is not None and not unsupported_spur(path, skeleton, response, widths, minimum_points):
            continue
        for x, y in path[:-1]:
            if (x, y) in protected:
                break
            ring = (
                skeleton[y - 1, x], skeleton[y - 1, x + 1], skeleton[y, x + 1], skeleton[y + 1, x + 1],
                skeleton[y + 1, x], skeleton[y + 1, x - 1], skeleton[y, x - 1], skeleton[y - 1, x - 1],
            )
            # 相邻前景须沿八邻域环构成一个连续段，删除后其余骨架仍然相连。
            if sum(value > 0 and ring[i - 1] == 0 for i, value in enumerate(ring)) != 1:
                break
            skeleton[y, x] = 0
            if removed is not None:
                removed[y, x] = 255


def _collect_corner_segments(junction_lines, endpoint_paths):
    corners = {}
    for line in junction_lines:
        for corner in line['indices']:
            corners[corner] = (line['start'], line['end'])

    for line in endpoint_paths:
        path = line['path']
        for index in find_vertices(np.asarray(path), epsilon=15):
            corners[path[index]] = (line['start'], line['end'])
    return corners


def _prepare_repair(skeleton):
    graph, junctions, endpoints = build_topology(skeleton)
    junction_lines = trace_junction_branches(graph, junctions, endpoints)
    endpoint_paths = trace_endpoint_paths(graph, junctions, endpoints)
    corners = _collect_corner_segments(junction_lines, endpoint_paths)
    candidates = tuple(dict.fromkeys((*endpoints, *corners)))
    return graph, endpoint_paths, corners, candidates


def _remove_isolated_pixels(skeleton):
    foreground = (skeleton != 0).astype(np.uint8)
    neighborhoods = cv2.boxFilter(foreground, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    skeleton[(foreground != 0) & (neighborhoods == 1)] = 0


def _remaining_endpoint_paths(skeleton):
    graph, junctions, endpoints = build_topology(skeleton)
    return trace_endpoint_paths(graph, junctions, endpoints)


def postprocess(raw_skeleton, image=None, *, foreground_mask=None, audit=None):
    """清理细化结果，提供原图时用荧光证据约束端点和拐点补线。"""
    if image is not None and image.shape[:2] != raw_skeleton.shape:
        raise ValueError("引导原图须与二维骨架尺寸一致")
    skeleton = clear_skeleton(raw_skeleton.copy())
    response = fluorescence_response(image) if image is not None else None
    widths = None
    removed = None
    if audit is not None:
        observed = skeleton.copy()
        removed = np.zeros_like(skeleton)
        audit['ambiguous'] = []
    graph, junctions, endpoints = build_topology(skeleton)
    deferred = set()
    if response is not None:
        mask = preprocess(image) if foreground_mask is None else foreground_mask
        widths = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        initial_paths = trace_endpoint_paths(graph, junctions, endpoints)
        nodes = set(junctions)
        deferred = {line['start'] for line in initial_paths if line['end'] in nodes
                    and unsupported_spur(line['path'], skeleton, response, widths, 27.5)}
    repair_breaks(endpoints, junctions, graph, skeleton, [], response, deferred)

    for stage in ("endpoints", "corners"):
        graph, junctions, endpoints = build_topology(skeleton)
        if stage == "endpoints" or response is None:
            lines = trace_junction_branches(graph, junctions, endpoints)
        if stage == "endpoints":
            minimum_points = sum(len(line['path']) for line in lines) / (5 * len(lines)) if lines else 0
        if response is None:
            _prune_junction_branches(skeleton, lines, minimum_points)
        else:
            _prune_spurs(skeleton, graph, junctions, endpoints, minimum_points, response, widths, removed)
        graph, paths, corners, candidates = _prepare_repair(skeleton)
        matches = _match_endpoints(paths, candidates) if stage == "endpoints" else _match_corners(corners, candidates)
        _connect_matches(skeleton, graph, matches, paths, response)

    if response is not None:
        paths = _remaining_endpoint_paths(skeleton)
        if connect_endpoints(skeleton, response, paths):
            paths = _remaining_endpoint_paths(skeleton)
        if connect_to_branches(skeleton, response, paths):
            paths = _remaining_endpoint_paths(skeleton)
        connect_to_branches(skeleton, response, paths, long_ridges=True)
        # Re-evaluate terminal types after a merge. A second pass can attach to a new side.
        for _ in range(2):
            graph, junctions, endpoints = build_topology(skeleton)
            paths = trace_endpoint_paths(graph, junctions, endpoints)
            lines = trace_junction_branches(graph, junctions, endpoints)
            corners = _collect_corner_segments(lines, paths)
            if not close_cell_boundaries(skeleton, response, paths, corners, junctions, lines, audit):
                break
        graph, junctions, endpoints = build_topology(skeleton)
        _prune_spurs(skeleton, graph, junctions, endpoints, minimum_points, response, widths, removed)
    _remove_isolated_pixels(skeleton)
    if audit is not None:
        inferred = (skeleton != 0) & ((observed == 0) | (removed != 0))
        audit['inferred'] = np.where(inferred, 255, 0).astype(np.uint8)
        audit['pruned_spurs'] = np.where((removed != 0) & (skeleton == 0), 255, 0).astype(np.uint8)
        audit['ambiguous'] = sorted(set(tuple(sorted(pair)) for pair in audit['ambiguous']))
    return skeleton
