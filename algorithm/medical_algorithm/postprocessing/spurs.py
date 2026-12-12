"""Distinguish free tips from short protrusions of a bright junction."""

import math

import numpy as np

from .profiles import longest_gap, ridge_profile


def unsupported_spur(path, skeleton, response, widths, minimum_points):
    p = np.asarray(path, dtype=int)
    limit = min(55, max(12, 2 * minimum_points))
    if len(p) < 2 or len(p) > max(32, limit) + 1:
        return False
    h, w = skeleton.shape
    tx, ty = p[0]
    x, y = p[-1]
    if min(tx, ty, w-1-tx, h-1-ty) <= 4:
        # A tooth with both tip and junction against the cut edge differs from a strand leaving the field.
        if len(p) <= 6 and min(x, y, w-1-x, h-1-y) <= 3:
            _, prominence, _ = ridge_profile(response, p)
            return np.median(prominence[:-1]) <= 0
        return False
    x0, y0 = max(0, x-18), max(0, y-18)
    nearby = skeleton[y0:y+19, x0:x+19] != 0
    rows, cols = np.ogrid[y0:y0+nearby.shape[0], x0:x0+nearby.shape[1]]
    distance_sq = (rows-y)**2 + (cols-x)**2
    nearby &= (distance_sq >= 7**2) & (distance_sq <= 18**2)
    inner = p[(np.abs(p[:, 0]-x) <= 18) & (np.abs(p[:, 1]-y) <= 18)]
    nearby[inner[:, 1]-y0, inner[:, 0]-x0] = False
    if not nearby.any():
        return False
    width = 2 * np.percentile(widths[y0:y+19, x0:x+19][nearby], 65)
    length = np.hypot(*np.diff(p, axis=0).T).sum()
    width_limit = min(limit, max(14, 5 * width))
    if length > max(32, width_limit):
        return False
    parent = np.percentile(response[y0:y+19, x0:x+19][nearby], 70)
    center, prominence, valid = ridge_profile(response, p)
    if valid.mean() < 0.85:
        return False
    distal = center[:max(2, math.ceil(0.60 * len(p)))]
    ridge = (prominence >= np.maximum(3, 0.15 * center)) & (center >= 5)
    distal_ridge = ridge[:len(distal)].mean()
    # A narrow or interrupted mask can underestimate the width of the parent TJ.
    near_background = np.median(distal) <= 4 and distal_ridge <= 0.35 and parent >= 12
    if length > width_limit and not near_background:
        return False
    interior = ridge[1:-2] if len(p) >= 5 else ridge[:-1]
    interrupted = longest_gap(interior) >= max(3, min(6, math.ceil(0.16 * len(p))))
    attachment = ridge[len(p)//2:-1]
    faint_flare = (len(p) <= 14 and length <= 1.5 * width and np.median(distal) < 0.35 * parent
                   and len(attachment) and attachment.mean() < 0.45)
    # At a genuine confluence one flank may enter the bright trunk. The center should
    # remain visible all the way from the independent distal ridge into that trunk.
    if (length > width and distal_ridge >= 0.80 and ridge.mean() >= 0.65 and not faint_flare
            and center.min() >= max(5, 0.40 * np.median(distal))):
        return False
    inside_blob = length <= width and interior.mean() < 0.5
    if not (inside_blob or faint_flare) and (
        np.median(distal) >= 0.58 * parent or (not interrupted and interior.mean() >= 0.45)
    ):
        return False
    # A bright continuation beyond the tip does not establish attachment to the junction.
    attached = (center[1:-1] >= max(5, 0.10 * parent)) | ridge[1:-1]
    if longest_gap(attached) >= 3:
        return True
    # A narrow continuation ahead of a weak tip can still be recovered by gap repair.
    direction = p[0] - p[min(7, len(p)-1)]
    norm = np.hypot(*direction)
    if norm:
        ahead = np.rint(p[0] + np.arange(2, 15)[:, None] * direction / norm).astype(int)
        levels, contrast, valid = ridge_profile(response, ahead)
        if np.mean(valid & (contrast >= np.maximum(4, 0.20 * levels)) & (levels >= 7)) >= 0.75 and not faint_flare:
            return False
    return True
