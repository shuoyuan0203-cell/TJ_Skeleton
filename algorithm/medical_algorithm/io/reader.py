"""从图像文件读取主算法使用的灰度数组。"""

import cv2


def read_grayscale(image_path):
    """读取 8 位灰度图像。无法解码时报告输入路径。"""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"无法读取图像：{image_path}")
    return image
