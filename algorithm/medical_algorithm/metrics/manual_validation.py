"""以透明笔迹为人工参考，评估 TJ 中心线和相互分离的闭合区域。"""

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .score_metrics import _binary_mask, _paired_masks


def trace_masks(image, threshold=128):
    """只接收透明底黑色笔迹。不能将本批 TIFF 直接转成灰度。"""
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 4 or a.dtype != np.uint8 or a[:, :, :3].any():
        raise ValueError("Expected an 8-bit black trace with alpha on transparent background")
    if not 1 <= threshold <= 255:
        raise ValueError("Expected alpha threshold in [1, 255]")
    ink = a[:, :, 3] >= threshold
    if not ink.any() or ink.all():
        raise ValueError("Empty or opaque trace")
    return ink, skeletonize(ink, method="zhang")


def ratio(x, y):
    return float(x / y) if y else float("nan")


def line_scores(prediction, reference, radii=(0, 1, 3, 5), distances=True):
    """两条已细化中心线的双向覆盖。方形容差半径 r 对应 Score4 的边长 2r+1。"""
    pred, ref = _paired_masks(prediction, reference)
    if not (pred.any() and ref.any()):
        raise ValueError("Both centerlines must be nonempty")
    out = dict(ref_px=int(ref.sum()), pred_px=int(pred.sum()))
    for name, source, target in (("sdr", ref, pred), ("precision", pred, ref)):
        distances_c = cv2.distanceTransform((~target).astype("uint8"), cv2.DIST_C, 3)[source]
        for r in radii:
            out[f"{name}_r{r}"] = float(np.mean(distances_c <= r))
        if distances:
            d = cv2.distanceTransform((~target).astype("uint8"), cv2.DIST_L2,
                                      cv2.DIST_MASK_PRECISE)[source]
            out[f"{name}_mean_distance_px"] = float(d.mean(dtype=np.float64))
            out[f"{name}_p95_distance_px"] = float(np.percentile(d, 95))
    for r in radii:
        p, s = out[f"precision_r{r}"], out[f"sdr_r{r}"]
        out[f"line_f1_r{r}"] = 2 * p * s / (p + s) if p + s else 0.0
    if distances:
        out["symmetric_mean_distance_px"] = (
            out["sdr_mean_distance_px"] + out["precision_mean_distance_px"]) / 2
    return out


@dataclass
class Regions:
    labels: np.ndarray  # 0 = skeleton, frame-connected background or excluded hole
    area: np.ndarray  # ids start at 1 in labels and in tables
    xy: np.ndarray
    beta1: int

    def __len__(self):
        return len(self.area)


def closed_regions(skeleton, min_area=100):
    """以中心线为界分割背景。所有孔洞计入 β1，面积筛选只用于区域分析。"""
    if min_area < 1:
        raise ValueError("Minimum area must be positive")
    sk = _binary_mask(skeleton, "skeleton")
    h, w = sk.shape
    n, label, stats, centers = cv2.connectedComponentsWithStatsWithAlgorithm(
        (~sk).astype(np.uint8), 4, cv2.CV_32S, cv2.CCL_SAUF)
    x, y, width, height, area = stats.T
    inside = (x > 0) & (y > 0) & (x + width < w) & (y + height < h)
    inside[0] = False
    keep = inside & (area >= min_area)
    lut = np.zeros(n, np.int32)
    lut[keep] = np.arange(1, int(keep.sum()) + 1)
    return Regions(lut[label], area[keep].astype(np.int64), centers[keep], int(inside.sum()))


def overlap_table(ref, pred):
    if ref.labels.shape != pred.labels.shape:
        raise ValueError("Reference and prediction must share the pixel grid")
    width = len(pred) + 1
    codes = ref.labels.astype(np.int64) * width + pred.labels
    counts = np.bincount(codes.ravel(), minlength=(len(ref) + 1) * width)
    return counts.reshape(len(ref) + 1, width)[1:, 1:]


def detection_scores(n_ref, n_pred, iou_sum, tp):
    return dict(tp=tp, fp=n_pred - tp, fn=n_ref - tp,
                region_precision=ratio(tp, n_pred), region_recall=ratio(tp, n_ref),
                region_f1=ratio(2 * tp, n_ref + n_pred),
                matched_iou=ratio(iou_sum, tp), pq=ratio(2 * iou_sum, n_ref + n_pred))


def region_scores(ref, pred):
    """严格 IoU > 0.50 保证互斥区域一一对应。合并和分割提示独立于匹配结果。"""
    inter = overlap_table(ref, pred)
    ar, ap = ref.area[:, None], pred.area[None, :]
    iou = inter / (ar + ap - inter)
    ri, pi = np.where(iou > 0.5)
    tp = len(ri)
    if len(set(ri)) != tp or len(set(pi)) != tp:
        raise RuntimeError("Matching is not one-to-one")
    # An event requires substantial contributions on both sides of the overlap.
    merge = (2 * inter >= ar) & (10 * inter >= ap)
    split = (2 * inter >= ap) & (10 * inter >= ar)
    merged = merge.sum(axis=0) >= 2
    split_ref = split.sum(axis=1) >= 2
    rel = (pred.area[pi] - ref.area[ri]) / ref.area[ri]
    scores = dict(n_ref=len(ref), n_pred=len(pred), count_error=abs(len(pred) - len(ref)),
                  ref_beta1=ref.beta1, pred_beta1=pred.beta1,
                  betti1_error=abs(pred.beta1 - ref.beta1),
                  **detection_scores(len(ref), len(pred), float(iou[ri, pi].sum()), tp),
                  merge_flags=int(merged.sum()), split_flags=int(split_ref.sum()),
                  area_bias=float(rel.mean()) if tp else np.nan,
                  area_mape=float(abs(rel).mean()) if tp else np.nan,
                  area_mdape=float(np.median(abs(rel))) if tp else np.nan,
                  area_mae_px2=float(abs(pred.area[pi]-ref.area[ri]).mean()) if tp else np.nan)
    for t in (75, 90):
        scores[f"region_f1_iou{t}"] = ratio(2 * np.count_nonzero(iou > t/100), len(ref) + len(pred))
    # One row per matched pair plus one row per unmatched reference or prediction.
    ref_hit, pred_hit = dict(zip(ri, pi)), set(pi)
    pairs = [(i, ref_hit.get(i)) for i in range(len(ref))]
    pairs += [(None, j) for j in range(len(pred)) if j not in pred_hit]
    rows = []
    for i, j in pairs:
        matched = i is not None and j is not None
        row = {"status": "TP" if matched else ("FN" if j is None else "FP")}
        for side, idx, reg in (("ref", i, ref), ("pred", j, pred)):
            if idx is not None:
                row.update({side + "_id": int(idx + 1), side + "_area": int(reg.area[idx]),
                            side + "_x": round(float(reg.xy[idx, 0]), 2),
                            side + "_y": round(float(reg.xy[idx, 1]), 2)})
        if matched:
            error = (int(pred.area[j]) - int(ref.area[i])) / int(ref.area[i])
            row.update(iou=float(iou[i, j]), area_relative_error=error,
                       area_ape=abs(error), intersection_px=int(inter[i, j]))
        else:
            candidates = iou[i, :] if j is None else iou[:, j]
            if candidates.size and candidates.max() > 0:
                row.update(best_other_id=int(candidates.argmax()+1), best_iou=float(candidates.max()))
        if j is not None and merged[j]:
            row["merged_ref_ids"] = " ".join(map(str, np.flatnonzero(merge[:, j]) + 1))
        if i is not None and split_ref[i]:
            row["split_pred_ids"] = " ".join(map(str, np.flatnonzero(split[i, :]) + 1))
        rows.append(row)
    return scores, rows
