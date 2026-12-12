"""Recalculate ZS, baseline and revised skeletons from the projected TIFFs."""
import argparse
import csv
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import ZipFile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import cv2
import numpy as np
from algorithm.medical_algorithm.algorithms.thinning import thin
from algorithm.medical_algorithm.baseline.refinement import postprocess as baseline
from algorithm.medical_algorithm.postprocessing.refinement import postprocess
from algorithm.medical_algorithm.preprocessing.morphology import preprocess

ROOT = Path(__file__).resolve().parents[1]
INDEX = Path(__file__).with_name("fields.csv")
METHODS = ("zs", "baseline", "revised")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def checked_inputs():
    items = read_rows(INDEX)
    if len({m["field_id"] for m in items}) != len(items) or not items:
        raise ValueError("Expected unique field IDs")
    seen = set()
    for m in items:
        fid = m["field_id"]
        if not fid.replace("-", "").isdigit():
            raise ValueError(f"Invalid field ID {fid}")
        for key, prefix, present in (
            ("tiff_path", "tiff", True),
            ("trace_file", "trace", m["full_field_annotated"] == "1"),
            ("roi_path", "roi", m["junction_annotated"] == "1"),
        ):
            if bool(m[key]) != present:
                raise ValueError(f"Inconsistent {key} for {fid}")
            if not present:
                continue
            path = (ROOT / m[key]).resolve()
            if path in seen or not path.is_relative_to(ROOT):
                raise ValueError(f"Invalid input path {path}")
            seen.add(path)
            with path.open("rb") as stream:
                observed = hashlib.file_digest(stream,"sha256").hexdigest()
            if observed != m[prefix + "_sha256"]:
                raise ValueError(f"Input hash mismatch for {path}")
        if m["roi_path"]:
            with ZipFile(ROOT / m["roi_path"]) as archive:
                n = sum(s.lower().endswith(".roi") for s in archive.namelist())
                if n != int(m["n_reference_junctions"]) or archive.testzip():
                    raise ValueError(f"Invalid ImageJ ROI ZIP for {fid}")
    print(f"Verified {len(seen)} inputs for {len(items)} fields.", flush=True)
    return items


def image(path, mode=cv2.IMREAD_GRAYSCALE):
    arr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), mode)
    if arr is None:
        raise ValueError(f"Cannot decode {path}")
    return arr


def save(path, array):
    ok, buf = cv2.imencode(".png", array)
    if not ok:
        raise OSError(path)
    path.write_bytes(buf.tobytes())


def extract_one(job):
    m, dest = job
    cv2.setNumThreads(1)
    fid = m["field_id"]
    raw = image(ROOT / m["tiff_path"])
    mask = preprocess(raw)
    zs = thin(mask)
    audit = {}
    with redirect_stdout(io.StringIO()):
        previous = baseline(zs.copy(), image=raw)
        final = postprocess(zs.copy(), image=raw, foreground_mask=mask, audit=audit)
    for name, layer in [("zs",zs), ("baseline",previous), ("revised",final),
                        ("inferred",audit["inferred"]), ("pruned_spurs",audit["pruned_spurs"])]:
        save(dest / name / f"{fid}.png", layer)
    return [(fid,*a,*b) for a,b in audit["ambiguous"]]


def extract(items, dest, workers):
    if workers < 1:
        raise ValueError("Workers must be positive")
    dest.mkdir(parents=True, exist_ok=False)
    for name in (*METHODS,"inferred","pruned_spurs"):
        (dest / name).mkdir()
    decisions = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(m, dest) for m in items]
        for i, rows in enumerate(pool.map(extract_one, jobs), 1):
            decisions.extend(rows)
            if i == 1 or i % 5 == 0 or i == len(items):
                print(f"Extracted {i}/{len(items)}", flush=True)
    header = ("field_id","x1","y1","x2","y2")
    write_rows(dest / "ambiguous.csv", [dict(zip(header,r)) for r in decisions], header)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--field", help="Optionally extract only the specified field ID")
    args = parser.parse_args()
    manifest = checked_inputs()
    if args.field:
        manifest = [m for m in manifest if m["field_id"] == args.field]
        if not manifest:
            parser.error("Unknown field ID")
    extract(manifest, args.output.resolve(), args.workers)

