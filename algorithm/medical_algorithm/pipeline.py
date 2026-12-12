"""组织预处理、细化、后处理、统计四个阶段，提供内存和路径入口。"""

import cv2

from .algorithms.thinning import thin
from .io.reader import read_grayscale
from .io.writer import write_branch_reports
from .metrics.branches import measure
from .postprocessing.refinement import postprocess
from .preprocessing.morphology import preprocess


def analyze_image(image, min_branch_length=5, *, audit=None):
    """在内存中运行四个阶段，返回单通道最终骨架及其统计结果。"""
    mask = preprocess(image)
    raw_skeleton = thin(mask)
    final_skeleton = postprocess(raw_skeleton, image=image, foreground_mask=mask, audit=audit)
    return final_skeleton, measure(final_skeleton, min_branch_length)


def Cros(image_path, report_dir="skeleton_analysis_results"):
    """兼容路径入口，返回 BGR 骨架、交叉点和端点路径。"""
    image = read_grayscale(image_path)
    final_skeleton, measurements = analyze_image(image)
    if report_dir is not None:
        write_branch_reports(measurements.branches, image_path, report_dir)
    color_skeleton = cv2.cvtColor(final_skeleton, cv2.COLOR_GRAY2BGR)
    return color_skeleton, measurements.junctions, measurements.endpoint_paths
