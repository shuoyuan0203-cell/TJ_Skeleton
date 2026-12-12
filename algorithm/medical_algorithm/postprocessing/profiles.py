"""Sample transverse fluorescence on a skeleton or a proposed path (x, y)."""

import numpy as np


def ridge_profile(response, points, radius=6):
    points = np.asarray(points, dtype=int)
    index = np.arange(len(points))
    tangents = points[np.minimum(index + 3, len(points) - 1)] - points[np.maximum(index - 3, 0)]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    lengths = np.hypot(*normals.T)
    normals = normals / np.maximum(lengths, 1)[:, None]
    offsets = np.array([-radius-1, -radius+1, -1, 0, 1, radius-1, radius+1])
    xy = np.rint(points[:, None, :] + normals[:, None, :] * offsets[None, :, None]).astype(int)
    h, w = response.shape
    valid = ((xy[:, :, 0] >= 0) & (xy[:, :, 0] < w) &
             (xy[:, :, 1] >= 0) & (xy[:, :, 1] < h)).all(axis=1) & (lengths > 0)
    values = response[xy[:, :, 1].clip(0, h-1), xy[:, :, 0].clip(0, w-1)].astype(float)
    center = values[:, 2:5].max(axis=1)
    flank = np.maximum(values[:, :2].mean(axis=1), values[:, -2:].mean(axis=1))
    return center, center - flank, valid


def longest_gap(supported):
    supported_indices = np.flatnonzero(np.r_[True, supported, True])
    return np.diff(supported_indices).max() - 1
