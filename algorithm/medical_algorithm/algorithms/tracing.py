"""沿骨架图追踪端点路径和交叉点分支，并识别路径上的折点。"""

from collections import deque

import numpy as np


def perpendicular_distance(point, start, end):
    """计算点到两端点所在直线的垂直距离。"""
    direction = end - start
    if np.all(direction == 0):
        return np.linalg.norm(point - start)
    offset = point - start
    cross = direction[0] * offset[1] - direction[1] * offset[0]
    return abs(cross) / np.linalg.norm(direction)


def rdp_recursion(points, start_idx, end_idx, epsilon, results):

    max_dist = 0
    split_idx = -1

    # 遍历中间点，寻找最大偏离点
    for i in range(start_idx + 1, end_idx):

        dist = perpendicular_distance(points[i], points[start_idx], points[end_idx])
        if dist > max_dist:
            max_dist = dist
            split_idx = i

    # 若距离超过阈值，递归处理子段
    if max_dist > epsilon:
        #print(points[split_idx],"超出阈值",max_dist,"距离","截至点：",points[start_idx],points[end_idx])
        rdp_recursion(points, start_idx, split_idx, epsilon, results)
        results.append(split_idx)

        rdp_recursion(points, split_idx, end_idx, epsilon, results)


def find_vertices(points, epsilon):
    """主函数：寻找所有折点索引"""
    vertices = []  # 端点默认保留
    rdp_recursion(points, 0, len(points) - 1, epsilon, vertices)
    return sorted(vertices)


def dfsbreak(graph, poi, breakpoints, crospoints, lineinformation):
    queue = deque(graph[poi])
    path = [poi]
    visited = {poi}
    while queue:
        current = queue.popleft()
        if current in visited:
            continue
        path.append(current)
        if current in breakpoints or current in crospoints:
            break
        visited.add(current)
        queue.extend(graph[current])

    lineinformation.append({'start': poi, 'end': path[-1], 'path': tuple(path)})


def dfs(graph, currP, cur_po, dfsvisited, crospoint, breakpoint, single_path):
    """按原访问顺序深度搜索，使用显式栈处理长分支。"""
    visited = set(dfsvisited)
    terminals = set(crospoint) | set(breakpoint)
    start_neighbors = set(graph[currP])
    stack = [iter(graph[cur_po])]
    while stack:
        neighbor = next(stack[-1], None)
        if neighbor is None:
            stack.pop()
            continue

        terminal = None
        for point in graph[neighbor]:
            if point != currP and point in terminals and point not in start_neighbors:
                terminal = point
        if terminal is not None:
            single_path.extend((neighbor, terminal))
            return True

        if neighbor != currP and neighbor not in visited:
            visited.add(neighbor)
            dfsvisited.append(neighbor)
            single_path.append(neighbor)
            stack.append(iter(graph[neighbor]))
    return False


def bfs(graph, currP,crospoint,breakpoint,lineinformation,crovisited):
    dfsvisited = []

    if currP not in dfsvisited:
        dfsvisited.append(currP)

    queues = []
    paths = []
    for neighbor in graph[currP]:
        if neighbor not in dfsvisited:
            dfsvisited.append(neighbor)
            new_ne = []
            new_ne.append(neighbor)
            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nx, ny = neighbor[0] + dx, neighbor[1] + dy
                if (nx, ny) in graph[currP] and (nx, ny) not in dfsvisited:
                    new_ne.append((nx, ny))
                    dfsvisited.append((nx, ny))

                else:
                    continue
            if new_ne:
                paths.append(new_ne)

                queues.append(deque(new_ne))


    for i, queue in enumerate(queues):
        bindices = []
        if not queue:
            print("问题点：", currP, "队列：", queues)
            continue

        cur_po = queue.pop()
        neighbors = set(graph[cur_po])  # 将邻居节点列表转换为集合
        all_visited = neighbors.issubset(dfsvisited)  # 判断邻居节点集合是否为 visit 的子集
        if all_visited:
            if queue:
                cur_po = queue.pop()
        single_path = []

        dfs(graph, currP, cur_po, dfsvisited, crospoint, breakpoint, single_path)
        '''分割线'''
        newpaths = paths[i] + single_path



        n=len(newpaths)-1
        end=tuple(newpaths[n])



        while n>0:
            if end in crospoint or end in breakpoint:
                break
            else:
                n=n-1
                end=tuple(newpaths[n])
        if (currP,end) not in crovisited and (end,currP) not in crovisited:
            crovisited.add((currP,end))
            path = np.array(newpaths)
            ep = 15
            vertics = find_vertices(path, ep)
            if vertics:
                for i in vertics:
                    bindices.append(tuple(path[i]))


            lineinformation.append({'start': currP, 'end': end, 'path': tuple(newpaths),'indices':bindices})





    return lineinformation


def trace_endpoint_paths(graph, junctions, endpoints):
    lines = []
    for endpoint in reversed(endpoints):
        dfsbreak(graph, endpoint, endpoints, junctions, lines)
    return lines


def trace_junction_branches(graph, junctions, endpoints):
    lines = []
    visited = set()
    for junction in reversed(junctions):
        bfs(graph, junction, junctions, endpoints, lines, visited)
    return lines


def deduplicate_crolineinformation_by_endpoints(crolineinformation, verbose=True):
    """
    基于start和end点来清除crolineinformation中的反向重复路径

    原理: 对于无向骨架，如果两条路径的start/end互换，则认为是同一条路径

    参数:
        crolineinformation (list): 原始的分支信息列表
        verbose (bool): 是否输出详细报告

    返回:
        cleaned_lines (list): 去重后的分支信息列表
        report (dict): 去重报告，包含统计信息

    示例:
        cleaned_crolineinformation, report = deduplicate_crolineinformation_by_endpoints(
            my_crolineinformation,
            verbose=True
        )
    """

    if not crolineinformation:
        return [], {'original_count': 0, 'unique_count': 0, 'removed_count': 0, 'removal_rate': 0.0}

    # 用来存储已经处理过的线路对
    seen_pairs = set()
    unique_lines = []
    duplicates_info = []

    for idx, line in enumerate(crolineinformation):
        start = line.get('start')
        end = line.get('end')

        if start is None or end is None:
            # 如果没有start或end信息，保留该线路
            unique_lines.append(line)
            continue

        # 将numpy类型转换为Python原生类型，确保可哈希
        start_tuple = (int(start[0]), int(start[1]))
        end_tuple = (int(end[0]), int(end[1]))

        # 创建一个规范化的对（较小的作为第一个）
        # 这样 (A, B) 和 (B, A) 都会映射到同一个规范对
        if start_tuple < end_tuple:
            pair = (start_tuple, end_tuple)
        else:
            pair = (end_tuple, start_tuple)

        # 检查是否已经见过这个对
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            unique_lines.append(line)
        else:
            duplicates_info.append({
                'index': idx,
                'start': start_tuple,
                'end': end_tuple,
                'pair': pair,
                'path_length': len(line.get('path', []))
            })

    original_count = len(crolineinformation)
    unique_count = len(unique_lines)
    removed_count = original_count - unique_count
    removal_rate = (removed_count / original_count * 100) if original_count > 0 else 0.0

    report = {
        'method': '基于Start/End点的去重',
        'original_count': original_count,
        'unique_count': unique_count,
        'removed_count': removed_count,
        'removal_rate': removal_rate,
        'duplicates_info': duplicates_info
    }

    if verbose:
        print("\n" + "=" * 80)
        print("crolineinformation 去重报告（基于Start/End点）")
        print("=" * 80)
        print(f"原始路径数: {original_count}")
        print(f"去重后路径数: {unique_count}")
        print(f"移除重复数: {removed_count}")
        print(f"重复率: {removal_rate:.2f}%")
        print("=" * 80)

        if duplicates_info and removed_count <= 20:
            print("\n被移除的重复路径详情:")
            print("-" * 80)
            for dup in duplicates_info:
                print(f"  索引 {dup['index']}: "
                      f"start={dup['start']}, end={dup['end']}, "
                      f"路径点数={dup['path_length']}")
            print("-" * 80)
        elif duplicates_info:
            print(f"\n共有 {removed_count} 条重复路径被移除")
            print("前10条重复路径详情:")
            print("-" * 80)
            for dup in duplicates_info[:10]:
                print(f"  索引 {dup['index']}: "
                      f"start={dup['start']}, end={dup['end']}, "
                      f"路径点数={dup['path_length']}")
            print(f"  ... 还有 {removed_count - 10} 条重复路径")
            print("-" * 80)

    return unique_lines, report
