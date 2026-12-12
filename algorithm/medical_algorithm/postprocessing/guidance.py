"""在原图的局部荧光信号中寻找受约束的断点连接。"""

import math

import cv2
import numpy as np
from scipy.cluster.hierarchy import DisjointSet
from scipy.spatial import KDTree
from skimage.graph import MCP_Geometric

from .profiles import longest_gap, ridge_profile


_MAX_GAP = 100
_MAX_RIDGE_SPAN = 200
_NEIGHBORHOOD = np.ones((3, 3), np.uint8)


def fluorescence_response(image):
    """在细化所用阈值之外保留局部弱荧光的对比度。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.25)
    background_scale = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    return cv2.morphologyEx(smooth, cv2.MORPH_TOPHAT, background_scale)


def _direction_cosine(direction, dx, dy):
    return (direction[0] * dx + direction[1] * dy) / math.hypot(dx, dy)


def _endpoint_directions(lines):
    directions = {}
    for line in lines:
        path = line["path"]
        start = path[0]
        inward = path[min(12, len(path) - 1)]
        dx, dy = start[0] - inward[0], start[1] - inward[1]
        length = math.hypot(dx, dy)
        if length:
            directions[start] = (dx / length, dy / length)
    return directions


def _points_toward(start, target, directions):
    dx, dy = target[0] - start[0], target[1] - start[1]
    return _direction_cosine(directions[start], dx, dy) >= 0.10


def _continuous_ridge(contrast, path, minimum_signal):
    """较长的弱线还须在连续横截面上高于两侧背景。"""
    positions = path[4:-4]
    tangents = path[8:] - path[:-8]
    norms = np.hypot(tangents[:, 0], tangents[:, 1])
    offsets = np.rint(5 * np.column_stack((-tangents[:, 1], tangents[:, 0])) / norms[:, None]).astype(int)
    left, right = positions + offsets, positions - offsets
    height, width = contrast.shape
    valid = (
        (np.minimum(left[:, 0], right[:, 0]) >= 0) & (np.maximum(left[:, 0], right[:, 0]) < height)
        & (np.minimum(left[:, 1], right[:, 1]) >= 0) & (np.maximum(left[:, 1], right[:, 1]) < width)
    )
    if valid.mean() < 0.90:
        return False
    center = contrast[tuple(positions[valid].T)]
    flanks = (contrast[tuple(left[valid].T)] + contrast[tuple(right[valid].T)]) / 2
    ridge = np.zeros(len(positions), dtype=bool)
    ridge[valid] = center >= flanks + max(1.5, minimum_signal / 3)
    # 拒绝局部落入背景、仅靠两端强信号拉高全程平均值的路径。
    window = min(20, len(ridge))
    window_counts = np.convolve(ridge, np.ones(window, dtype=int), mode="valid")
    return ridge[valid].mean() >= 0.75 and window_counts.min() >= 0.4 * window


def _supported_path(skeleton, response, start, target, directions, max_span=_MAX_GAP, *, closure=False):
    sx, sy = start
    tx, ty = target
    dx, dy = tx - sx, ty - sy
    distance = math.hypot(dx, dy)
    if distance <= 1 or distance > max_span:
        return None
    radius = min(22 if distance <= _MAX_GAP else 32, max(5, math.ceil(0.25 * distance)))
    height, width = skeleton.shape
    x0 = max(1, min(sx, tx) - radius)
    x1 = min(width - 1, max(sx, tx) + radius + 1)
    y0 = max(1, min(sy, ty) - radius)
    y1 = min(height - 1, max(sy, ty) + radius + 1)
    ys, xs = np.ogrid[y0:y1, x0:x1]
    along = np.clip(((xs - sx) * dx + (ys - sy) * dy) / distance**2, 0.0, 1.0)
    offset = np.hypot(xs - sx - along * dx, ys - sy - along * dy)

    occupied = skeleton[y0:y1, x0:x1]
    if closure:
        corridor = (occupied != 0) & (offset <= max(4, 0.16 * distance))
        _, nearby = cv2.connectedComponents(corridor.astype(np.uint8), connectivity=8)
        if nearby[sy - y0, sx - x0] == nearby[ty - y0, tx - x0]:
            return None
    near_skeleton = cv2.dilate(occupied, _NEIGHBORHOOD) != 0
    near_anchors = ((xs - sx)**2 + (ys - sy)**2 <= 9) | ((xs - tx)**2 + (ys - ty)**2 <= 9)
    allowed = (offset <= radius) & (~near_skeleton | near_anchors) & (occupied == 0)
    local_start, local_target = (sy - y0, sx - x0), (ty - y0, tx - x0)
    allowed[local_start] = allowed[local_target] = True

    contrast = response[y0:y1, x0:x1].astype(np.float32)
    # 相对局部底噪自适应，同时保留灰度低于全局阈值的细线。
    minimum_signal = max(4.0, 1.25 * float(np.median(contrast[allowed])))
    costs = 1.0 + 5.0 / (1.0 + (contrast / minimum_signal)**2)
    costs += 0.5 * (offset / radius)**2
    costs[~allowed] = np.inf
    search = MCP_Geometric(costs)
    distances, _ = search.find_costs([local_start], [local_target], find_all_ends=False)
    if not np.isfinite(distances[local_target]):
        return None
    path = np.asarray(search.traceback(local_target))
    if len(path) <= 2:
        return None
    rows, cols = path.T
    support = cv2.dilate(contrast, _NEIGHBORHOOD)
    supported = support[rows[1:-1], cols[1:-1]] >= minimum_signal
    coverage = supported.mean()
    if coverage < 0.60 or (closure and distance <= 20):
        # A few pixels dominate the percentage on a short gap. Check the ridge itself.
        if not (distance <= 20 and len(supported) >= 3 and coverage >= 0.40):
            return None
        if coverage < 0.60 and not all(
            anchor in directions and _direction_cosine(directions[anchor], vx, vy) >= 0.65
            for anchor, vx, vy in ((start, dx, dy), (target, -dx, -dy))
        ):
            return None
        points = np.column_stack((cols + x0, rows + y0))
        center, prominence, valid = ridge_profile(response, points)
        ridge = (valid & (prominence >= np.maximum(3, 0.15 * center)))[1:-1]
        if ridge.mean() < 0.75 or longest_gap(ridge) > 2:
            return None
    if longest_gap(supported) > 8:
        return None
    if (distance > _MAX_GAP or (closure and distance > 20)) and (
        coverage < 0.85 or not _continuous_ridge(contrast, path, minimum_signal)
    ):
        return None
    if closure and distance > 20:
        center, prominence, valid = ridge_profile(response, np.column_stack((cols + x0, rows + y0)))
        bilateral = (valid & (prominence >= np.maximum(2, 0.11 * center)))[3:-3]
        if bilateral.mean() < 0.70 or longest_gap(bilateral) > 8:
            return None
    steps = np.diff(path, axis=0)
    length = np.hypot(steps[:, 0], steps[:, 1]).sum()
    if length > 1.5 * distance + 2:
        return None
    anchor_offset = min(6, len(path) - 1)
    for anchor, step in (
        (start, path[anchor_offset] - path[0]),
        (target, path[-1 - anchor_offset] - path[-1]),
    ):
        if anchor in directions and _direction_cosine(directions[anchor], step[1], step[0]) < 0.10:
            return None

    score = distances[local_target] / distance + 0.5 * distance / _MAX_GAP
    if closure and len(path) > 12:
        # Penalize turns over several pixels, independent of digital staircase steps.
        before, after = path[6:-6] - path[:-12], path[12:] - path[6:-6]
        norms = np.maximum(1, np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1))
        score += np.mean(1 - (before * after).sum(axis=1) / norms)
    return score, rows[1:-1] + y0, cols[1:-1] + x0


def connect_proposals(skeleton, response, matches, endpoint_paths):
    """验证拓扑模型提出的连接，对实际将相接的两端沿荧光寻路。"""
    directions = _endpoint_directions(endpoint_paths)
    proposals = []
    for start, target in matches.items():
        x, y = start
        tx, ty = target
        # 原几何延长线可能先抵达另一支。该接触点单独接受距离和图像证据检验。
        while (x, y) != target and math.hypot(x - start[0], y - start[1]) <= _MAX_GAP:
            x += int(tx > x) - int(tx < x)
            y += int(ty > y) - int(ty < y)
            if skeleton[y, x]:
                break
        reached = (x, y)
        alternatives = [target]
        if reached != target and skeleton[y, x]:
            alternatives.append(reached)
        for actual in alternatives:
            result = _supported_path(skeleton, response, start, actual, directions)
            if result is not None:
                score, rows, cols = result
                proposals.append((score, start, actual, rows, cols))
    return _apply_proposals(skeleton, proposals)


def connect_endpoints(skeleton, response, endpoint_paths):
    """补查两端局部切向相容的短断裂。"""
    directions = _endpoint_directions(endpoint_paths)
    candidates = tuple(sorted(directions))
    if len(candidates) < 2:
        return False

    tree = KDTree(candidates)
    proposals = []
    for first, second in sorted(tree.query_pairs(_MAX_GAP)):
        start, target = candidates[first], candidates[second]
        if not (_points_toward(start, target, directions) and _points_toward(target, start, directions)):
            continue
        result = _supported_path(skeleton, response, start, target, directions)
        if result is not None:
            score, rows, cols = result
            proposals.append((score, start, target, rows, cols))

    return _apply_proposals(skeleton, proposals)


def _apply_proposals(skeleton, proposals, labels=None):
    used_anchors = set()
    new_pixels = set()
    components = None
    if labels is not None:
        components = DisjointSet(range(int(labels.max()) + 1))
    for _, start, target, rows, cols in sorted(proposals, key=lambda proposal: proposal[:3]):
        if start in used_anchors or target in used_anchors:
            continue
        if components is not None:
            a, b = labels[start[1], start[0]], labels[target[1], target[0]]
            if components.connected(a, b):
                continue
        pixels = list(zip(rows.tolist(), cols.tolist()))
        if any(
            (y + dy, x + dx) in new_pixels
            for y, x in pixels
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ):
            continue
        skeleton[rows, cols] = 255
        used_anchors.update((start, target))
        new_pixels.update(pixels)
        if components is not None:
            components.merge(a, b)
    return bool(new_pixels)


def _branch_candidates(labels, start, direction, min_span, max_span):
    """在端点朝向的扇区寻找另一段现有骨架的落点。"""
    x, y = start
    x0, y0 = max(0, x - max_span), max(0, y - max_span)
    local = labels[y0:y + max_span + 1, x0:x + max_span + 1]
    own_branch = labels[y, x]
    rows, cols = np.nonzero((local != 0) & (local != own_branch))
    dx, dy = cols + x0 - x, rows + y0 - y
    forward = dx * direction[0] + dy * direction[1]
    lateral = np.abs(dx * direction[1] - dy * direction[0])
    distances = np.hypot(dx, dy)
    valid = (forward > 1) & (min_span < distances) & (distances <= max_span)
    if min_span:
        valid &= forward > 0.30 * distances
        spacing, max_candidates, per_component = 16, 12, 5
    else:
        valid &= lateral <= np.minimum(26, 3 + 0.45 * forward)
        spacing, max_candidates, per_component = 9, 4, 4
    indices = np.flatnonzero(valid)
    order = np.argsort((lateral + 0.25 * distances)[indices], kind="stable")
    candidates = []
    counts = {}
    for index in indices[order]:
        cx, cy = int(cols[index] + x0), int(rows[index] + y0)
        component = labels[cy, cx]
        if counts.get(component, 0) >= per_component:
            continue
        if all(math.hypot(px - cx, py - cy) >= spacing for px, py in candidates):
            candidates.append((cx, cy))
            counts[component] = counts.get(component, 0) + 1
            if len(candidates) == max_candidates:
                break
    return candidates


def connect_to_branches(skeleton, response, endpoint_paths, long_ridges=False):
    """端点沿弱线止于另一段已有骨架，补回缺少第三支的交叉点。"""
    count, labels = cv2.connectedComponents(skeleton, connectivity=8)
    if count <= 2:
        return False
    min_span, max_span = (_MAX_GAP, _MAX_RIDGE_SPAN) if long_ridges else (0, _MAX_GAP)
    directions = _endpoint_directions(endpoint_paths)
    proposals = []
    for start, direction in directions.items():
        candidates = _branch_candidates(labels, start, direction, min_span, max_span)
        if long_ridges:
            candidates.extend(
                target for target in directions
                if labels[target[1], target[0]] != labels[start[1], start[0]]
                and min_span < math.hypot(target[0] - start[0], target[1] - start[1]) <= max_span
                and _points_toward(start, target, directions)
            )
        for target in dict.fromkeys(candidates):
            if target in directions and not _points_toward(target, start, directions):
                continue
            result = _supported_path(skeleton, response, start, target, directions, max_span)
            if result is not None:
                score, rows, cols = result
                proposals.append((score, start, target, rows, cols))
    return _apply_proposals(skeleton, proposals, labels)
