"""对二值掩膜进行 Zhang–Suen 细化。"""

import cv2


def thin(binary_mask):
    """用 Zhang–Suen 算法细化单通道 0/255 掩膜。"""
    return cv2.ximgproc.thinning(binary_mask)
