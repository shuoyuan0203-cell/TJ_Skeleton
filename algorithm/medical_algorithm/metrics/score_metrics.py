"""单幅二值 TJ 骨架的连通性与参考骨架评分。"""

from numbers import Integral

import cv2
import numpy as np
from skimage.measure import euler_number
from skimage.morphology import skeletonize


def _binary_mask(image, name):
    mask = np.asarray(image)
    if mask.ndim != 2 or not mask.size:
        raise ValueError(f"{name} must be a nonempty 2D array")
    if mask.dtype.kind not in "buif" or ((mask != 0) & (mask != 1) & (mask != 255)).any():
        raise ValueError(f"{name} must be a binary foreground mask (0/1 or 0/255)")
    return mask.astype(bool, copy=False)


def _paired_masks(prediction, reference):
    prediction = _binary_mask(prediction, "prediction")
    reference = _binary_mask(reference, "reference")
    if prediction.shape != reference.shape:
        raise ValueError("prediction and reference must share the same pixel grid")
    return prediction, reference


def _count_components(mask, connectivity):
    count, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    return count - 1


def foreground_component_count(skeleton, *, connectivity=8):
    """计算前景连通域数。默认采用 8 邻接，背景不计入。"""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    return _count_components(_binary_mask(skeleton, "skeleton"), connectivity)


def _betti_number_1(mask):
    return _count_components(mask, 8) - int(euler_number(mask, connectivity=2))


def betti_number_1(skeleton):
    """用 8 邻接前景和 4 邻接背景计算闭合孔洞数 β₁。"""
    return _betti_number_1(_binary_mask(skeleton, "skeleton"))


def betti_1_error(prediction, reference):
    """计算未膨胀的预测与参考掩膜之间的 β₁ 绝对差。"""
    prediction, reference = _paired_masks(prediction, reference)
    return abs(_betti_number_1(prediction) - _betti_number_1(reference))


def skeleton_detection_rate(prediction, reference, *, kernel_size=3, thin_reference=True):
    """计算落在预测掩膜方形容差带内的参考中心线像素比例。

    kernel_size 是方核边长。thin_reference=True 与 Score4 的 SDR 一致。
    传入已提取的参考中心线并设为 False 可复现 Score.py 的算式。
    """
    prediction, reference = _paired_masks(prediction, reference)
    if not isinstance(kernel_size, Integral) or kernel_size < 1:
        raise ValueError("kernel_size must be a positive integer")
    reference_line = skeletonize(reference) if thin_reference else reference
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(prediction.astype(np.uint8), kernel)
    matched = np.count_nonzero(dilated & reference_line)
    return float(matched / (np.count_nonzero(reference_line) + 1e-6))


def legacy_background_count_error(prediction, reference):
    """复现 Score.py 对补集使用 8 邻接的连通域数差。"""
    prediction, reference = _paired_masks(prediction, reference)
    return abs(_count_components(~prediction, 8) - _count_components(~reference, 8))
