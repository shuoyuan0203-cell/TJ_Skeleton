"""Full-field centerline, topology and enclosure comparisons with transparent traces."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import skimage

from algorithm.medical_algorithm.metrics.manual_validation import (
    closed_regions, detection_scores, line_scores, region_scores, trace_masks,
)
from algorithm.medical_algorithm.metrics.score_metrics import (
    betti_number_1, foreground_component_count, skeleton_detection_rate,
)
from .extract import ROOT, METHODS, image as load, write_rows as write_table

THRESHOLDS = (128, 64, 192, 1)
GROUPS = ("Normal", "Pathological", "All")


def save(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.dtype == bool:
        arr = arr.astype(np.uint8) * 255
    ok, data = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 5])
    if not ok:
        raise ValueError(path)
    path.write_bytes(data.tobytes())
    if not np.array_equal(load(path, mode=cv2.IMREAD_UNCHANGED), arr):
        raise ValueError(f"PNG did not round-trip for {path}")


def alignment(raw, line, limit=10):
    smoothed = cv2.GaussianBlur(raw.astype(np.float32), (7, 7), 1.5)
    template = line[limit:-limit, limit:-limit].astype(np.float32)
    cross = cv2.matchTemplate(smoothed, template, cv2.TM_CCORR_NORMED)
    x, y = cv2.minMaxLoc(cross)[3]
    return dict(best_dx=x-limit, best_dy=y-limit, unshifted_correlation=float(cross[limit, limit]),
                gray_on_trace=float(raw[line].mean()), gray_global=float(raw.mean()))


def analyze_case(job):
    m, known, maps, out = job
    cv2.setNumThreads(1)
    fields, pairs, traces, sensitivity = [], [], [], []
    fid = m["field_id"]
    base = dict(field_id=fid, analysis_group=m["analysis_group"])
    raw = load(ROOT / m["tiff_path"])
    trace = load(ROOT / m["trace_file"], cv2.IMREAD_UNCHANGED)
    if trace.shape[:2] != raw.shape:
        raise ValueError(f"Grid mismatch for {fid}")
    methods = {name: load(maps / name / f"{fid}.png") for name in METHODS}
    predictions = {}
    pred_meta = {}
    for name, img in methods.items():
        reg = closed_regions(img)
        ncc = foreground_component_count(img)
        if reg.beta1 != betti_number_1(img):
            raise ValueError(f"Euler cross-check failed for {fid} {name}")
        if name != "zs":
            if (ncc, len(reg)) != (int(known[name+"_components"]), int(known[name+"_enclosures"])):
                raise ValueError(f"Prior counts disagree for {fid} {name}")
        predictions[name] = reg
        pred_meta[name] = dict(pred_ncc=ncc)
        save(out/f"lines/{name}/{fid}.png", img)
        save(out/f"regions/{name}/{fid}.png", reg.labels.astype("uint16"))
    for threshold in THRESHOLDS:
        ink, line = trace_masks(trace, threshold)
        ref = closed_regions(line)
        if ref.beta1 != betti_number_1(ink) or ref.beta1 != betti_number_1(line):
            raise ValueError(f"Topology changed on thinning {fid}, alpha {threshold}")
        ref_ncc = foreground_component_count(line)
        if ref_ncc != foreground_component_count(ink):
            raise ValueError(f"Component count changed on thinning {fid}, alpha {threshold}")
        if threshold == 128:
            save(out/f"manual_binary/{fid}.png", ink)
            save(out/f"lines/manual/{fid}.png", line)
            save(out/f"regions/manual/{fid}.png", ref.labels.astype("uint16"))
            traces.append(dict(**base, specimen_code=m["specimen_code"], junction_annotated=m["junction_annotated"],
                               trace_file=m["trace_file"], trace_sha256=m["trace_sha256"],
                               tiff_path=m["tiff_path"], tiff_sha256=m["tiff_sha256"],
                               height=raw.shape[0], width=raw.shape[1], nonzero_alpha_px=int((trace[:,:,3]>0).sum()),
                               alpha_ge128_px=int(ink.sum()), centerline_px=int(line.sum()),
                               ref_ncc=ref_ncc, ref_beta1=ref.beta1, ref_regions=len(ref),
                               min_region_px=int(ref.area.min()) if len(ref) else None,
                               max_region_px=int(ref.area.max()) if len(ref) else None,
                               **alignment(raw, line)))
        for name, pred in predictions.items():
            key = dict(**base, method=name)
            reg_metrics, instances = region_scores(ref, pred)
            primary = threshold == 128
            line_metrics = line_scores(methods[name], line, (0, 1, 3, 5) if primary else (3,), distances=primary)
            record = dict(**key, ref_ncc=ref_ncc, **pred_meta[name], **reg_metrics, **line_metrics)
            sensitivity.append(dict(alpha_min=threshold, min_area=100, **record))
            if not primary:
                continue
            for r in (1, 3):
                legacy = skeleton_detection_rate(methods[name], line, kernel_size=2*r+1, thin_reference=False)
                if abs(legacy-line_metrics[f"sdr_r{r}"]) > 1e-8:
                    raise ValueError(f"SDR disagrees with Score4 for {fid} {name}")
            fields.append(record)
            pairs.extend(dict(**key, **item) for item in instances)
        if threshold == 128:
            for min_area in (1, 1000, 5000):
                alternative = closed_regions(line, min_area)
                for name, mask in methods.items():
                    alt, _ = region_scores(alternative, closed_regions(mask, min_area))
                    sensitivity.append(dict(alpha_min=threshold, min_area=min_area,
                                            **base, method=name, **alt))
    return fields, pairs, traces, sensitivity


def select(rows, group, method=None):
    return [r for r in rows if (group == "All" or r["analysis_group"] == group)
            and (method is None or r["method"] == method)]


def summarize(fields, pairs):
    averages, pooled, contrasts, common = [], [], [], []
    targets = ("sdr_r3", "precision_r3", "line_f1_r3", "symmetric_mean_distance_px",
               "betti1_error", "count_error", "region_f1", "matched_iou", "pq", "area_mape", "area_mdape")
    losses = {"symmetric_mean_distance_px", "betti1_error", "count_error", "area_mape", "area_mdape"}
    for group in GROUPS:
        for name in METHODS:
            f = select(fields, group, name)
            hits = [p for p in select(pairs, group, name) if p["status"] == "TP"]
            key = dict(analysis_group=group, method=name, fields=len(f))
            agg = key.copy()
            for metric in f[0]:
                if metric in ("field_id", "analysis_group", "method"):
                    continue
                values = [r[metric] for r in f]
                agg[metric+"_mean"] = np.mean(values)
                agg[metric+"_sd"] = np.std(values, ddof=1) if len(f)>1 else None
            averages.append(agg)
            totals = {k: sum(r[k] for r in f) for k in ("n_ref", "n_pred", "merge_flags", "split_flags")}
            s = detection_scores(totals["n_ref"], totals["n_pred"], sum(p["iou"] for p in hits), len(hits))
            errors = [p["area_ape"] for p in hits]
            pooled.append(dict(**key, **totals, **s, area_mdape=np.median(errors) if errors else None,
                               area_mape=np.mean(errors) if errors else None,
                               area_bias=np.mean([p["area_relative_error"] for p in hits]) if hits else None,
                               area_q1=np.percentile(errors,25) if errors else None,
                               area_q3=np.percentile(errors,75) if errors else None))
        f = select(fields, group, "revised")
        for name in METHODS[:2]:
            comp = {row["field_id"]:row for row in select(fields, group, name)}
            for metric in targets:
                delta = np.array([r[metric]-comp[r["field_id"]][metric] for r in f])
                change = -delta if metric in losses else delta
                contrasts.append(dict(analysis_group=group, comparator=name, metric=metric,
                                      revised_minus_comparator=np.mean(delta),
                                      improved=int((change>1e-12).sum()), equal=int((abs(change)<=1e-12).sum()),
                                      worsened=int((change< -1e-12).sum())))
        by_case = {}
        for name in ("baseline", "revised"):
            for p in select(pairs, group, name):
                if p["status"] == "TP":
                    by_case.setdefault((p["field_id"],p["ref_id"]), {})[name] = p
        both = [v for v in by_case.values() if len(v) == 2]
        n = sum(row["n_ref"] for row in f)
        joint = dict(analysis_group=group, ref_regions=n, matched_by_both=len(both),
                     only_baseline=sum(set(v)=={"baseline"} for v in by_case.values()),
                     only_revised=sum(set(v)=={"revised"} for v in by_case.values()),
                     neither=n-len(by_case))
        for name in ("baseline", "revised"):
            if both:
                joint[name+"_mape"] = np.mean([v[name]["area_ape"] for v in both])
                joint[name+"_mean_iou"] = np.mean([v[name]["iou"] for v in both])
        common.append(joint)
    return averages, pooled, contrasts, common



def evaluate(manifest, prior, maps, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    fields, pairs, traces, sensitivity = [], [], [], []
    jobs = [(m,prior[m["field_id"]],maps,out) for m in manifest if m["trace_file"]]
    jobs.sort(key=lambda j: (j[0]["analysis_group"], j[0]["field_id"]))
    with ProcessPoolExecutor(max_workers=min(2,workers)) as pool:
        for f,p,t,s in pool.map(analyze_case, jobs):
            fields.extend(f)
            pairs.extend(p)
            traces.extend(t)
            sensitivity.extend(s)
            print(f"Evaluated trace {t[0]['field_id']} ({len(traces)}/{len(jobs)})", flush=True)
    averages, pooled, contrasts, common = summarize(fields, pairs)
    for name, rows in (("annotation_qc", traces), ("per_field",fields), ("region_pairs",pairs),
                       ("sensitivity",sensitivity), ("field_means",averages), ("pooled_regions",pooled),
                       ("paired_differences",contrasts), ("common_regions",common)):
        write_table(out/f"{name}.csv",rows)
    (out/"settings.json").write_text(json.dumps(dict(
        python=sys.version.split()[0], cv2=cv2.__version__, numpy=np.__version__, skimage=skimage.__version__,
        main_alpha_min=128, alpha_min_values=THRESHOLDS, primary_square_radius=3, min_area_px2=100,
        strict_iou_threshold=0.5, case_count=len(traces), input_manifest="evaluation/fields.csv"
    ), indent=2), encoding="utf8")



