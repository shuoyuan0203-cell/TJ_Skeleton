"""将测量结果写入原有格式的分支统计报告和 CSV。"""

import csv
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from ..data.structures import Branch


def print_crolineinformation_statistics(branches_info: Sequence[Branch], output_file=None):
    """
    打印并可选地保存 crolineinformation 统计信息，包括长度、弯曲度、直线性比率。

    Args:
        branches_info: 经过 analyze_crolineinformation 处理后的分支序列。
        output_file (str, optional): 报告保存的文件路径。如果为 None，则只打印到控制台。
    """

    # 辅助函数，用于将内容同时打印到控制台和文件
    def _write_output(content):
        try:
            print(content)
        except UnicodeEncodeError as error:
            # Windows 的重定向输出可能使用 GBK，文件仍写入完整的 UTF-8 内容。
            printable = content.encode(error.encoding, errors="backslashreplace").decode(error.encoding)
            print(printable)
        if f:
            f.write(content + "\n")

    f = None
    if output_file:
        try:
            # 确保目录存在
            output_dir = os.path.dirname(output_file)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            f = open(output_file, 'w', encoding='utf-8')
            _write_output(f"报告将保存到: {output_file}")
        except IOError as e:
            print(f"错误: 无法创建或写入文件 {output_file}: {e}")
            f = None  # 如果文件操作失败，则只打印到控制台

    try:
        _write_output("\n" + "=" * 70)
        _write_output("骨架分支分析详细报告 (基于crolineinformation)")
        _write_output("=" * 70)


        total_branches = len(branches_info)
        _write_output(f"1. 总体统计信息\n{'-' * 70}")
        _write_output(f"检测总分支数 (过滤后): {total_branches}\n")

        if not branches_info:
            _write_output("没有可用于统计的分支信息。")
            return

        lengths = np.array([branch.length_px for branch in branches_info])
        curvatures = np.array([branch.tortuosity for branch in branches_info])
        straightness_ratios = np.array([branch.straightness_ratio for branch in branches_info])

        # 2. 路径长度分析
        _write_output(f"2. 路径长度分析 (单位: 像素)\n{'-' * 70}")
        _write_output(f"  最小值: {np.min(lengths):.2f} px")
        _write_output(f"  最大值: {np.max(lengths):.2f} px")
        _write_output(f"  平均值: {np.mean(lengths):.2f} px")
        _write_output(f"  中位数: {np.median(lengths):.2f} px")
        _write_output(f"  标准差: {np.std(lengths):.2f} px")

        # 变异系数
        cv = (np.std(lengths) / np.mean(lengths)) * 100 if np.mean(lengths) > 0 else 0
        _write_output(f"  变异系数 (CV): {cv:.2f}%")
        _write_output(f"  范围 (Range): {np.max(lengths) - np.min(lengths):.2f} px")
        _write_output("长度分析解读:")
        _write_output(f"  • 分支长度差异{'大' if cv > 50 else '相对均匀'}, 变异系数高达 {cv:.1f}%")
        _write_output(
            f"  • 中位数 ({np.median(lengths):.2f}) {'<' if np.median(lengths) < np.mean(lengths) else '>='} 平均值 ({np.mean(lengths):.2f}), 表示 {'右偏分布 (存在少数极长分支)' if np.median(lengths) < np.mean(lengths) else '相对均匀或左偏分布'}")
        _write_output(f"  • 说明存在少数极长分支拉高平均值, 而大多数分支相对较短。\n")

        # 3. 弯曲度分析
        _write_output(f"3. 弯曲度分析 (0=直线, 数值越大越弯曲)\n{'-' * 70}")
        _write_output(f"  最小值: {np.min(curvatures):.6f}")
        _write_output(f"  最大值: {np.max(curvatures):.6f}")
        _write_output(f"  平均值: {np.mean(curvatures):.6f}")
        _write_output(f"  中位数: {np.median(curvatures):.6f}")
        _write_output(f"  四分位距 (IQR): {np.percentile(curvatures, 75) - np.percentile(curvatures, 25):.6f}\n")
        _write_output("弯曲度分析解读:")
        _write_output(
            f"  • 平均弯曲度为 {np.mean(curvatures):.3f}, 表示整体分支{'较直' if np.mean(curvatures) < 0.3 else '较为弯曲'}")
        _write_output(
            f"  • 中位数 {'<' if np.median(curvatures) < np.mean(curvatures) else '>='} 平均值, 表明{'存在少数极度弯曲的分支' if np.median(curvatures) < np.mean(curvatures) else '弯曲度分布相对均匀'}")
        _write_output(
            f"  • 最大弯曲度 {np.max(curvatures):.3f} 表示{'存在极弯曲分支' if np.max(curvatures) > 0.8 else '分支弯曲程度普遍不高'}")
        _write_output(
            f"  • 直线分支{'居多' if np.mean(curvatures) < 0.2 else '并非主流'}, 弯曲分支为{'少数' if np.mean(curvatures) < 0.2 else '一定比例'}\n")

        # 4. 直线性比率分析
        _write_output(f"4. 直线性比率分析 (1=完全直线, 0=高度弯曲)\n{'-' * 70}")
        _write_output(f"  最小值: {np.min(straightness_ratios):.4f}")
        _write_output(f"  最大值: {np.max(straightness_ratios):.4f}")
        _write_output(f"  平均值: {np.mean(straightness_ratios):.4f}")
        _write_output(f"  平均弯曲比例: {(1 - np.mean(straightness_ratios)) * 100:.2f}%\n")
        _write_output("直线性分析解读:")
        _write_output(f"  • 平均直线性比率 {np.mean(straightness_ratios):.4f}, 接近1表示非常直")
        _write_output(f"  • 大约 {(np.mean(straightness_ratios)) * 100:.1f}% 的分支保持相对直线形态")
        _write_output(
            f"  • 骨架网络整体{'规整' if np.mean(straightness_ratios) > 0.8 else '较为弯曲'}, 没有过多剧烈弯曲\n")

        # 5. 分支长度分类统计
        _write_output(f"5. 分支长度分类统计\n{'-' * 70}")
        # 定义分位数作为长度类别阈值
        q25, q50, q75 = np.percentile(lengths, [25, 50, 75])
        _write_output(f"  极短分支 (< {q25:.1f} px):")
        _write_output(f"    可能是噪声、毛刺或细小结构。建议在某些应用中可能需要过滤。")
        _write_output(f"  短分支 ({q25:.1f} - {q50:.1f} px):")
        _write_output(f"    代表局部细节特征。")
        _write_output(f"  中等分支 ({q50:.1f} - {q75:.1f} px):")
        _write_output(f"    代表主要结构的大部分。")
        _write_output(f"  长分支 (> {q75:.1f} px):")
        _write_output(f"    代表贯穿结构的主体。\n")

        # 6. 综合分析与建议
        _write_output(f"6. 综合分析与建议\n{'-' * 70}")
        _write_output("(1) 骨架质量评估:")
        _write_output(f"    • 总分支数较多 ({total_branches} 条), 表示结构复杂或存在细节")
        _write_output(f"    • 整体直线性{'高' if np.mean(straightness_ratios) > 0.8 else '中等'}, 表示骨架提取相对规整")
        _write_output(f"    • 弯曲度分布合理, 没有过度的不规则性\n")
        _write_output("(2) 潜在改进:")
        _write_output(f"    • 考虑对长度 < {q25:.1f} px 的极短分支进行过滤")
        _write_output(f"    • 检查高弯曲度分支 (例如，弯曲度 > 0.8 的分支) 是否为真实结构或噪声")
        _write_output(f"    • 验证是否存在重复或冗余的分支识别\n")  # 针对去重后的数据，这应该不是问题了
        _write_output("(3) 应用建议:")
        _write_output(f"    • 形态学特征: 可使用长度和弯曲度作为特征向量")
        _write_output(f"    • 图像分割评估: 高直线性表示分割效果良好")
        _write_output(f"    • 病理分析: 若适用, 弯曲度异常可能指示异常结构\n")

        # 7. 统计指标汇总表
        _write_output(f"7. 统计指标汇总表\n{'-' * 70}")
        _write_output(f"{'指标':<20} {'最小值':<15} {'平均值':<15} {'中位数':<15} {'最大值':<15}")
        _write_output(f"{'-' * 70}")
        _write_output(
            f"{'路径长度(px)':<20} {np.min(lengths):<15.2f} {np.mean(lengths):<15.2f} {np.median(lengths):<15.2f} {np.max(lengths):<15.2f}")
        _write_output(
            f"{'弯曲度':<20} {np.min(curvatures):<15.6f} {np.mean(curvatures):<15.6f} {np.median(curvatures):<15.6f} {np.max(curvatures):<15.6f}")
        _write_output(
            f"{'直线性比率':<20} {np.min(straightness_ratios):<15.4f} {np.mean(straightness_ratios):<15.4f} {'N/A':<15} {np.max(straightness_ratios):<15.4f}")  # 直线性比率中位数意义不大
        _write_output(f"{'-' * 70}\n")

        # 8. 分支详细信息 (前50条)
        _write_output(f"8. 分支详细信息 (前50条)\n{'-' * 70}")
        _write_output(f"{'ID':<6} {'长度':<10} {'点数':<8} {'弯曲度':<12} {'直线性':<10} {'起点':<20} {'终点':<20}")
        _write_output(f"{'-' * 70}")
        for branch in branches_info[:50]:
            start = str(branch.start) if branch.start is not None else ""
            end = str(branch.end) if branch.end is not None else ""
            _write_output(f"{branch.id:<6} {branch.length_px:<10.2f} {branch.point_count:<8} "
                          f"{branch.tortuosity:<12.6f} {branch.straightness_ratio:<10.4f} "
                          f"{start:<20} {end:<20}")

        if len(branches_info) > 50:
            _write_output(f"... 还有 {len(branches_info) - 50} 条分支未显示详细信息。")
        _write_output("=" * 70)
        _write_output("报告生成完毕")
        _write_output("=" * 70)

    finally:
        if f:
            f.close()


def export_crolineinformation_to_csv(
    branches_info: Sequence[Branch], filename='crolineinformation_branches_filtered.csv'
):
    """
    将分析后的分支信息导出为CSV文件。

    Args:
        branches_info: 经过 analyze_crolineinformation 处理后的分支序列。
        filename (str): 导出的CSV文件路径。
    """
    try:
        # 确保目录存在
        output_dir = os.path.dirname(filename)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            # 定义CSV头部
            fieldnames = ['id', 'start_x', 'start_y', 'end_x', 'end_y',
                          'length', 'curvature', 'straightness_ratio', 'point_count', 'path']

            # 使用csv.writer手动写入，以更好地控制path的格式
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(fieldnames)  # 写入头部

            for branch in branches_info:
                start_x, start_y = branch.start if branch.start is not None else ('', '')
                end_x, end_y = branch.end if branch.end is not None else ('', '')

                # 将路径点转换为 (x,y);(x,y);... 字符串格式
                path_str = ';'.join(f"({x},{y})" for x, y in branch.path)

                csv_writer.writerow([
                    branch.id,
                    start_x,
                    start_y,
                    end_x,
                    end_y,
                    f"{branch.length_px:.2f}",
                    f"{branch.tortuosity:.6f}",
                    f"{branch.straightness_ratio:.4f}",
                    branch.point_count,
                    path_str
                ])
        print(f"\n分支详细信息已成功导出到: {filename}")
    except Exception as e:
        print(f"错误: 导出CSV文件失败 {filename}: {e}")


def write_branch_reports(branches, image_path, report_dir):
    if not branches:
        print("没有符合条件的分支进行统计和报告。")
        return

    directory = Path(report_dir)
    directory.mkdir(parents=True, exist_ok=True)
    image_name = Path(image_path).stem
    report_file = directory / f"{image_name}_branch_analysis_report.txt"
    csv_file = directory / f"{image_name}_branches_filtered.csv"
    print_crolineinformation_statistics(branches, output_file=report_file)
    export_crolineinformation_to_csv(branches, filename=csv_file)
