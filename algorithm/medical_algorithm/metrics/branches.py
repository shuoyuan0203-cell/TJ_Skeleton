"""根据最终骨架计算拓扑和基于像素路径的分支指标。"""

import math
from typing import Tuple

import cv2

from ..algorithms.topology import build_topology
from ..algorithms.tracing import (
    deduplicate_crolineinformation_by_endpoints,
    trace_endpoint_paths,
    trace_junction_branches,
)
from ..data.structures import Branch, SkeletonMeasurements


def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def calculate_branch_metrics_from_path(path):
    """
    根据给定的像素路径计算分支的长度、弯曲度和直线性比率。
    路径中的点可以是 (np.int64, np.int64) 格式。
    """
    if not path or len(path) < 2:
        return {'length': 0.0, 'curvature': 0.0, 'straightness_ratio': 1.0, 'point_count': len(path)}

    # 确保点是标准Python int类型，以便计算
    processed_path = [(int(p[0]), int(p[1])) for p in path]

    # 计算路径长度
    path_length = 0.0
    for i in range(len(processed_path) - 1):
        path_length += euclidean_distance(processed_path[i], processed_path[i + 1])

    # 计算直线距离（起点到终点）
    straight_distance = euclidean_distance(processed_path[0], processed_path[-1])

    # 避免除以零
    straightness_ratio = 1.0
    curvature = 0.0

    if path_length > 0:
        straightness_ratio = straight_distance / path_length
        # 弯曲度定义为 (路径长度 - 直线距离) / 路径长度
        # 或者是 1 - straightness_ratio
        # 这里为了数值越大越弯曲，使用 1 - ratio
        curvature = 1.0 - straightness_ratio

    return {
        'length': path_length,
        'curvature': curvature,
        'straightness_ratio': straightness_ratio,
        'point_count': len(processed_path)
    }


def analyze_crolineinformation(crolineinformation, min_length=5) -> Tuple[Branch, ...]:
    """
    遍历 crolineinformation 列表，为每个分支计算其长度、弯曲度和直线性比率。
    并过滤掉长度小于 min_length 的分支。

    Args:
        crolineinformation (list): 包含 'start', 'end', 'path' 键的字典列表。
        min_length (float): 过滤分支的最小长度阈值。

    Returns:
        通过长度过滤的分支元组。start 和 end 来自拓扑追踪记录。
    """
    branches_info = []
    original_branch_count = len(crolineinformation)
    filtered_branch_count = 0

    print(f"\n开始分析 {original_branch_count} 条原始 crolineinformation 分支...")

    for i, branch_data in enumerate(crolineinformation):
        path = branch_data.get('path')
        if not path:
            print(f"警告: 分支 {i} 没有 'path' 信息，跳过。")
            continue

        metrics = calculate_branch_metrics_from_path(path)

        if metrics['length'] < min_length:
            filtered_branch_count += 1
            continue  # 过滤掉过短的分支

        start = branch_data.get('start')
        end = branch_data.get('end')
        branches_info.append(Branch(
            id=i,
            start=(int(start[0]), int(start[1])) if start is not None else None,
            end=(int(end[0]), int(end[1])) if end is not None else None,
            path=tuple((int(x), int(y)) for x, y in path),
            length_px=metrics['length'],
            straightness_ratio=metrics['straightness_ratio'],
        ))

    print(
        f"分析完成。原始分支数: {original_branch_count}, 过滤掉 {filtered_branch_count} 条小于 {min_length} px 的分支。")
    print(f"最终用于统计的分支数: {len(branches_info)}")
    return tuple(branches_info)


def measure(final_skeleton, min_branch_length=5):
    """在最终骨架上重建拓扑，按像素路径长度过滤并统计分支。"""
    graph, junctions, endpoints = build_topology(final_skeleton)
    lines = trace_junction_branches(graph, junctions, endpoints)
    unique_lines, _ = deduplicate_crolineinformation_by_endpoints(lines, verbose=False)
    branches = analyze_crolineinformation(unique_lines, min_length=min_branch_length)
    component_count, _ = cv2.connectedComponents(final_skeleton, connectivity=8)
    return SkeletonMeasurements(
        junctions=junctions,
        endpoints=endpoints,
        connected_components=component_count - 1,
        branches=branches,
        endpoint_paths=trace_endpoint_paths(graph, junctions, endpoints),
    )
