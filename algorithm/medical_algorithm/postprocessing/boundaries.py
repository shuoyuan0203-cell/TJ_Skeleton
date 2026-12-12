"""Recover missing sides of cells whose surrounding network is already connected."""

import math
from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial import KDTree

from .guidance import _MAX_GAP, _MAX_RIDGE_SPAN, _apply_proposals, _endpoint_directions, _supported_path


def _local_bends(skeleton, candidates):
    # Trace simplification can nominate a row of adjacent pixels on one strand.
    # Verify that two distinct arms really leave the pixel, then keep one bend per neighborhood.
    ring_y, ring_x = np.ogrid[-10:11, -10:11]
    ring = (ring_x**2 + ring_y**2 >= 7**2) & (ring_x**2 + ring_y**2 <= 10**2)
    height, width = skeleton.shape
    bends = []
    for x, y in candidates:
        if min(x, y, width-1-x, height-1-y) < 10:
            continue
        local = skeleton[y-10:y+11, x-10:x+11]
        if not local[10, 10]:
            continue
        _, center_labels = cv2.connectedComponents(local, connectivity=8)
        exits = (center_labels == center_labels[10, 10]) & ring
        count, _, stats, centers = cv2.connectedComponentsWithStats(exits.astype(np.uint8), connectivity=8)
        if count != 3 or stats[1:, cv2.CC_STAT_AREA].min() < 2:
            continue
        arms = centers[1:] - 10
        norms = np.linalg.norm(arms, axis=1)
        if norms.min() < 5:
            continue
        cosine = np.dot(arms[0], arms[1]) / norms.prod()
        if -0.95 < cosine < 0.50:
            bends.append((-cosine, (x, y), arms + (x, y)))
    kept = {}
    occupied = set()
    for _, (x, y), arms in sorted(bends, key=lambda bend: bend[:2]):
        if (x, y) in occupied:
            continue
        kept[x, y] = tuple(map(tuple, arms))
        occupied.update((x+dx, y+dy) for dx in range(-7, 8) for dy in range(-7, 8) if dx*dx+dy*dy <= 49)
    return kept


def _faces_gap(anchor, other, directions, corners):
    delta = np.subtract(other, anchor)
    unit = delta / np.hypot(*delta)
    if anchor in directions:
        return np.dot(directions[anchor], unit) > 0.25
    # A missing third arm normally exits the outside of the existing bend.
    for end in corners[anchor]:
        arm = np.subtract(end, anchor)
        if np.dot(arm, unit) > 0.32 * np.hypot(*arm):
            return False
    return True


def _local_spans(anchors, junctions, lines):
    junctions = set(junctions)
    centers, lengths = [], []
    for line in lines:
        a, b = line['start'], line['end']
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if a in junctions and b in junctions and length >= 20:
            centers.append((np.add(a, b) / 2))
            lengths.append(length)
    if not lengths:
        return dict.fromkeys(anchors, _MAX_RIDGE_SPAN)
    _, indices = KDTree(centers).query(anchors, k=min(9, len(lengths)))
    local = np.asarray(lengths)[indices].reshape(len(anchors), -1)
    spans = np.clip(1.8 * np.median(local, axis=1), _MAX_GAP, _MAX_RIDGE_SPAN)
    return dict(zip(anchors, spans))


def _side_contacts(skeleton, near, start, direction, span):
    h, w = skeleton.shape
    dx, dy = direction
    steps = np.arange(4, span + 1)
    hits = set()
    for angle in np.deg2rad([0, -15, 15, -30, 30]):
        unit = (dx * np.cos(angle) - dy * np.sin(angle), dx * np.sin(angle) + dy * np.cos(angle))
        ray = start + steps[:, None] * unit
        xy = np.rint(ray).astype(int)
        inside = (xy[:, 0] >= 1) & (xy[:, 0] < w-1) & (xy[:, 1] >= 1) & (xy[:, 1] < h-1)
        xy, ray = xy[inside], ray[inside]
        contacts = np.flatnonzero(near[xy[:, 1], xy[:, 0]])
        if len(contacts):
            i = contacts[0]
            x, y = xy[i]
            rows, cols = np.nonzero(skeleton[y-1:y+2, x-1:x+2])
            points = np.column_stack((cols + x-1, rows + y-1))
            hits.add(tuple(points[np.argmin(np.linalg.norm(points - ray[i], axis=1))]))
    return hits


def _transverse_contact(skeleton, target, rows, cols):
    x, y = target
    x0, y0 = max(0, x-5), max(0, y-5)
    ys, xs = np.nonzero(skeleton[y0:y+6, x0:x+6])
    points = np.column_stack((xs, ys))
    if len(points) < 3:
        return False
    _, axes = np.linalg.eigh(np.cov(points.T))
    i = -min(6, len(rows))
    incoming = np.array([cols[i] - x, rows[i] - y])
    return abs(np.dot(axes[:, -1], incoming)) < 0.82 * np.linalg.norm(incoming)


def close_cell_boundaries(skeleton, response, paths, corners, junctions, lines, audit=None):
    directions = _endpoint_directions(paths)
    segments = corners
    corners = _local_bends(skeleton, corners)
    h, w = skeleton.shape
    anchors = sorted(p for p in directions.keys() | corners.keys()
                     if 4 < p[0] < w-5 and 4 < p[1] < h-5)
    if not anchors:
        return False
    _, labels = cv2.connectedComponents(skeleton, connectivity=8)
    spans = _local_spans(anchors, junctions, lines)
    candidates = {}
    for i, j in sorted(KDTree(anchors).query_pairs(_MAX_RIDGE_SPAN)):
        a, b = anchors[i], anchors[j]
        if math.dist(a, b) > min(spans[a], spans[b]) or labels[a[1], a[0]] != labels[b[1], b[0]]:
            continue
        if a in corners and b in corners and segments[a] == segments[b]:
            continue
        if _faces_gap(a, b, directions, corners) and _faces_gap(b, a, directions, corners):
            candidates[a, b] = False

    near = cv2.dilate(skeleton, np.ones((3, 3), np.uint8))
    terminals = list(directions) + list(junctions)
    terminal_tree = KDTree(terminals) if terminals else None
    for start in anchors:
        if start not in directions:
            continue
        for target in _side_contacts(skeleton, near, start, directions[start], spans[start]):
            if labels[start[1], start[0]] != labels[target[1], target[0]]:
                continue
            if terminal_tree.query(target)[0] <= 7 or target in corners:
                continue
            candidates[start, target] = True

    proposals = []
    alternatives = defaultdict(list)
    for (start, target), lateral in candidates.items():
        result = _supported_path(skeleton, response, start, target, directions, _MAX_RIDGE_SPAN, closure=True)
        if result is None:
            continue
        score, rows, cols = result
        if lateral and not _transverse_contact(skeleton, target, rows, cols):
            continue
        # An explicit tip or bend is a better localized landing than a nearby ray intersection.
        score += 0.15 * lateral
        proposals.append((score, start, target, rows, cols))
        alternatives[start].append((score, target))
        alternatives[target].append((score, start))

    ambiguous = set()
    for anchor, options in alternatives.items():
        options.sort()
        best, contact = options[0]
        if any(score < 1.10 * best and math.dist(other, contact) > 16 for score, other in options[1:]):
            ambiguous.add(anchor)
            if audit is not None:
                audit['ambiguous'].extend((anchor, other) for score, other in options if score < 1.10 * best)
    return _apply_proposals(skeleton, [p for p in proposals if p[1] not in ambiguous and p[2] not in ambiguous])
