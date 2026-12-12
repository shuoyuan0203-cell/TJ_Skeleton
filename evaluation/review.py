"""Numerical review of unmatched enclosures, small loops and sensitivity to thresholds."""
import cv2
import numpy as np

from .extract import read_rows as read_table, write_rows as write_table, image as load
from .traces import GROUPS, METHODS, select


def as_numbers(row):
    result = {}
    for k, v in row.items():
        if not v:
            continue
        if k in ("field_id", "analysis_group", "method", "status", "merged_ref_ids", "split_pred_ids"):
            result[k] = v
        else:
            n = float(v)
            result[k] = (int(n) if n.is_integer() else round(n, 8)) if np.isfinite(n) else None
    return result


def layer(root, fid, name):
    labels = load(root/f"regions/{name}/{fid}.png", mode=cv2.IMREAD_UNCHANGED)
    sk = load(root/f"lines/{name}/{fid}.png") > 0
    # Independently identify background connected to the frame for unmatched objects.
    _, complement = cv2.connectedComponents((~sk).astype("uint8"), connectivity=4)
    ids = np.unique(np.concatenate([complement[0], complement[-1], complement[:,0], complement[:,-1]]))
    exterior = np.isin(complement, ids[ids>0])
    if np.any(exterior & (labels>0)):
        raise ValueError("Exterior region included")
    return labels, exterior


def exterior_overlap(labels, exterior):
    num = np.bincount(labels[exterior], minlength=int(labels.max())+1)
    return num[1:] / np.bincount(labels.ravel())[1:]


def small_loop_check(root, pairs):
    """Spatial check only. Junction annotations do not establish cell identity."""
    rois = read_table(root/"junction_contrast.csv")
    results = []
    for pair in pairs:
        if pair["method"] != "revised" or pair.get("ref_area", 5000) >= 5000:
            continue
        row = {k: pair[k] for k in ("field_id", "analysis_group", "ref_id", "ref_area", "ref_x", "ref_y", "status")}
        points = [r for r in rois if r["field_id"] == row["field_id"]]
        row["junction_rois_available"] = int(bool(points))
        if points:
            x, y = row["ref_x"], row["ref_y"]
            dx = np.array([float(r["center_x"]) - x for r in points])
            dy = np.array([float(r["center_y"]) - y for r in points])
            normalized = np.hypot(dx / [float(r["radius_x"]) for r in points],
                                  dy / [float(r["radius_y"]) for r in points])
            i = int(normalized.argmin())
            row.update(closest_normalized_roi=points[i]["roi"], normalized_distance=float(normalized[i]),
                       inside_junction_roi=int(normalized[i] <= 1), nearest_center_px=float(np.hypot(dx, dy).min()))
        results.append(row)
    return results


def omit_one_field(rows):
    """Repeat the paired comparison without each individual field in turn."""
    differences = []
    baseline = {r["field_id"]:r for r in rows if r["method"]=="baseline"}
    for group in GROUPS:
        current = select(rows, group, "revised")
        for case in current:
            remaining = [r for r in current if r["field_id"]!=case["field_id"]]
            if not remaining:
                continue
            result = dict(analysis_group=group, omitted=case["field_id"], fields=len(remaining))
            for k in ("line_f1_r3", "region_f1", "pq", "area_mape", "betti1_error"):
                result[k+"_delta"] = np.mean([r[k]-baseline[r["field_id"]][k] for r in remaining])
            differences.append(result)
    return differences


def build(root, out):
    cv2.setNumThreads(1)
    def data(table):
        return [as_numbers(r) for r in read_table(out/(table+".csv"))]
    qc = read_table(out/"annotation_qc.csv")
    fields, pairs = data("per_field"), data("region_pairs")
    issues, sensitivity = [], []
    for row in qc:
        fid = row["field_id"]
        ref, background = layer(out, fid, "manual")
        for method in METHODS:
            pred, outer = layer(out, fid, method)
            ref_outer, pred_outer = exterior_overlap(ref, outer), exterior_overlap(pred, background)
            m = next(f for f in fields if f["field_id"]==fid and f["method"]==method)
            rows = [r for r in pairs if r["field_id"]==fid and r["method"]==method]
            if (len(ref_outer),len(pred_outer)) != (m["n_ref"],m["n_pred"]):
                raise ValueError("Wrong label range")
            for r in rows:
                if r["status"] == "FN":
                    r["other_exterior_fraction"] = round(float(ref_outer[r["ref_id"]-1]),6)
                if r["status"] == "FP":
                    r["other_exterior_fraction"] = round(float(pred_outer[r["pred_id"]-1]),6)
                if (r["status"] != "TP" or r.get("area_ape", 0) > .10 or
                        "merged_ref_ids" in r or "split_pred_ids" in r):
                    r["review"] = 1
                    if method == "revised":
                        issues.append(r)
    groups = data("sensitivity")
    for alpha, area in dict.fromkeys((r["alpha_min"],r["min_area"]) for r in groups):
        subset = [r for r in groups if r["alpha_min"]==alpha and r["min_area"]==area]
        for group in GROUPS:
            for name in METHODS:
                rows = select(subset,group,name)
                summary = dict(alpha_min=alpha,min_area=area,analysis_group=group,method=name,fields=len(rows))
                for k in ("n_ref","n_pred","tp","fp","fn"):
                    summary[k] = sum(r[k] for r in rows)
                for k in ("region_f1","pq","area_mape","betti1_error","line_f1_r3"):
                    if k in rows[0]:
                        summary[k+"_mean"] = float(np.mean([r[k] for r in rows]))
                sensitivity.append(summary)
    if issues:
        write_table(out/"review_queue.csv",issues)
    small = small_loop_check(root, pairs)
    if small:
        write_table(out/"small_loop_qc.csv", small)
    write_table(out/"leave_one_out.csv", omit_one_field(fields))
    write_table(out/"sensitivity_summary.csv",sensitivity)

