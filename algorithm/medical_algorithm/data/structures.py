"""像素坐标、统计分支和单张图像的测量结果。"""

from dataclasses import dataclass
from typing import Optional, Tuple


Point = Tuple[int, int]


@dataclass(frozen=True)
class Branch:
    """最终骨架上的一条统计分支，坐标使用 (x, y)。"""

    id: int
    start: Optional[Point]
    end: Optional[Point]
    path: Tuple[Point, ...]
    length_px: float
    straightness_ratio: float

    @property
    def point_count(self) -> int:
        return len(self.path)

    @property
    def tortuosity(self) -> float:
        return 1.0 - self.straightness_ratio


@dataclass
class SkeletonMeasurements:
    """最终骨架的拓扑信息和通过长度过滤的分支指标。"""

    junctions: tuple
    endpoints: tuple
    connected_components: int
    branches: Tuple[Branch, ...]
    endpoint_paths: list
