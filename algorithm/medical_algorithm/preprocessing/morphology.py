"""将原图转换为供细化使用的形态学掩膜。"""

import cv2
import numpy as np


def preprocess(image):
    """将 8 位灰度或 BGR 原图转换成用于细化的二值掩膜。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.medianBlur(gray, 5)
    _, mask = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    eroded = cv2.erode(opened, kernel, iterations=1)
    closing_kernel = np.ones((15, 15), np.uint8)
    return cv2.morphologyEx(eroded, cv2.MORPH_CLOSE, closing_kernel)
