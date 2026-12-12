"""Compare three skeleton methods with ellipse annotations in the original grid."""
import io
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .extract import ROOT, METHODS, image, read_rows, write_rows
from .groups import summarize
from algorithm.medical_algorithm.algorithms.topology import build_topology
from algorithm.medical_algorithm.metrics.branches import measure
from algorithm.medical_algorithm.metrics.manual_validation import closed_regions


def read_rois(path):
    boxes = []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if name.lower().endswith(".roi"):
                b = archive.read(name)
                if len(b) < 16 or b[:4] != b"Iout" or b[6] != 2:
                    raise ValueError(f"Expected an ImageJ ellipse in {path}: {name}")
                y0, x0, y1, x1 = struct.unpack_from(">hhhh", b, 8)
                if x1 <= x0 or y1 <= y0:
                    raise ValueError(f"Invalid ellipse in {path}: {name}")
                boxes.append((name, (x0+x1)/2, (y0+y1)/2, (x1-x0)/2, (y1-y0)/2))
    return boxes


def match(distance, allowed):
    # A dummy penalty greater than the sum of all feasible distances makes match
    # cardinality primary and Euclidean distance the tie-breaker.
    n, m = distance.shape
    penalty = (n+1) * (np.max(distance[allowed], initial=0.0) + 1)
    costs = np.full((n,m+n),penalty)
    costs[:,:m] = np.where(allowed,distance,2*penalty)
    rows, cols = linear_sum_assignment(costs)
    selected = cols < m
    assert allowed[rows[selected],cols[selected]].all()
    return set(rows[selected]), cols[selected]


def contrast_scores(gray, centers):
    scores = []
    for x, y in centers:
        x0, x1 = max(0, int(np.floor(x-20))), min(gray.shape[1], int(np.ceil(x+20))+1)
        y0, y1 = max(0, int(np.floor(y-20))), min(gray.shape[0], int(np.ceil(y+20))+1)
        yy, xx = np.ogrid[y0:y1,x0:x1]
        rr = (xx-x)**2 + (yy-y)**2
        crop = gray[y0:y1,x0:x1]
        score = float(np.percentile(crop[rr<=25],90)-float(np.median(crop[(rr>=100)&(rr<=400)])))
        scores.append(score)
    return scores


def measure_field(job):
    m, maps, ambiguous = job
    cv2.setNumThreads(1)
    fid = m["field_id"]

    def layer(key):
        return image(maps / key / f"{fid}.png")

    sk = layer("revised")
    previous = layer("baseline")
    with redirect_stdout(io.StringIO()):
        measured = measure(sk)
        _, old_junctions, old_ends = build_topology(previous)
    bs = measured.branches
    if not bs:
        raise ValueError(f"No measurable branches in {fid}")
    r = dict(field_id=fid, analysis_group=m["analysis_group"], specimen_code=m["specimen_code"],
             tiff=m["tiff_path"].split("/")[-1], annotated=int(m["junction_annotated"]),
             ref_n=m["n_reference_junctions"],
             baseline_components=cv2.connectedComponents(previous, connectivity=8)[0]-1,
             revised_components=measured.connected_components,
             baseline_junctions=len(old_junctions), revised_junctions=len(measured.junctions),
             baseline_endpoints=len(old_ends), revised_endpoints=len(measured.endpoints),
             baseline_enclosures=len(closed_regions(previous)), revised_enclosures=len(closed_regions(sk)),
             skeleton_pixels=int(np.count_nonzero(sk)),
             inferred_pixels=int(np.count_nonzero(layer("inferred"))),
             pruned_pixels=int(np.count_nonzero(layer("pruned_spurs"))),
             ambiguous_candidate_pairs=ambiguous, branches=len(bs),
             mean_branch_length_px=np.mean([b.length_px for b in bs]),
             mean_straightness=np.mean([b.straightness_ratio for b in bs]),
             mean_tortuosity=np.mean([b.tortuosity for b in bs]))
    if not r["annotated"]:
        return r, []
    raw = image(ROOT / m["tiff_path"])
    ref = read_rois(ROOT / m["roi_path"])
    if len(ref) != int(r["ref_n"]):
        raise ValueError(f"Reference count mismatch {fid}")
    coords = np.array([(x,y) for _,x,y,ax,ay in ref])
    radii = np.array([(ax,ay) for _,x,y,ax,ay in ref])
    scores = contrast_scores(raw,coords)
    order = sorted(range(len(ref)),key=lambda i:(scores[i],ref[i][2],ref[i][1],ref[i][0]))
    low = set(order[:len(order)//3])
    records = [dict(field_id=fid, analysis_group=m["analysis_group"], roi=name,
                    center_x=x,center_y=y,radius_x=ax,radius_y=ay,
                    local_contrast=round(scores[i],5),lower_third=int(i in low))
               for i,(name,x,y,ax,ay) in enumerate(ref)]
    for label, points in [("zs",build_topology(layer("zs"))[1]),("baseline",old_junctions),
                          ("revised",measured.junctions)]:
        pred = np.array(sorted(points)).reshape(-1,2)
        distance = cdist(coords,pred)
        for tol in (5,8,10,15,"ellipse"):
            if tol == "ellipse":
                diff = (coords[:,None,:]-pred[None,:,:])/radii[:,None,:]
                allowed = np.sum(diff**2,axis=2)<=1+1e-12
            else:
                allowed = distance<=tol
            hit,_ = match(distance,allowed)
            prefix = f"{label}_{tol}_"
            tp = len(hit)
            r.update({prefix+"tp":tp,prefix+"fp":len(pred)-tp,prefix+"fn":len(ref)-tp})
            if tol==5:
                r.update({label+"_low_hits":len(hit&low),label+"_other_hits":len(hit-low),
                          "low_ref":len(low),"other_ref":len(ref)-len(low)})
                for i,rec in enumerate(records):
                    rec[label+"_matched_5px"] = int(i in hit)
    return r, records


def pooled_junctions(records):
    rows = []
    for group in ("Normal", "Pathological", "All"):
        selected = [r for r in records if r["annotated"] and
                    (group == "All" or r["analysis_group"] == group)]
        for method in METHODS:
            for tol in (5,8,10,15,"ellipse"):
                tp,fp,fn = (sum(r[f"{method}_{tol}_{k}"] for r in selected) for k in ("tp","fp","fn"))
                stat = dict(analysis_group=group, method=method, tolerance=tol, fields=len(selected),
                            tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else None,
                            recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn))
                if tol == 5:
                    for band in ("low","other"):
                        stat[band+"_recall"] = (sum(r[f"{method}_{band}_hits"] for r in selected) /
                                                sum(r[band+"_ref"] for r in selected))
                rows.append(stat)
    return rows


def evaluate(manifest, maps, output, workers):
    counts = Counter(q["field_id"] for q in read_rows(maps / "ambiguous.csv"))
    fields, marks = [], []
    jobs = [(m, maps, counts[m["field_id"]]) for m in manifest]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record, points in pool.map(measure_field, jobs):
            fields.append(record)
            marks.extend(points)
    write_rows(output/"field_results.csv",fields)
    write_rows(output/"junction_contrast.csv",marks)
    write_rows(output/"group_summary.csv",summarize(read_rows(output/"field_results.csv")))
    write_rows(output/"junction_summary.csv",pooled_junctions(fields))
    print(f"Measured {len(fields)} fields and {len(marks)} annotated junctions.",flush=True)
    return {r["field_id"]:r for r in fields}

