"""Evaluate retinal pigment epithelial tight-junction skeletons.

Run from the extracted directory with Python 3.12.4.

    python -m pip install -r algorithm/requirements.txt
    python -B -m evaluation.run --verify-only
    python -B -m evaluation.run --output ../TJ_results --workers 2

For a single-field extraction without scoring, use the following command.

    python -B -m evaluation.extract --field 9322-2 --output ../one_field --workers 1

The main analysis reads the projected TIFFs, ImageJ ellipse archives and RGBA
tracings listed in fields.csv. Leave the individual ROI ZIPs intact. Only 20
of the 75 fields have junction labels and 10 have traces. Four have both.
Fields without a label are excluded from the corresponding reference score.
All distances are in pixels. Blank calibration means no verified physical scale.

The three methods are Zhang-Suen thinning, the preceding fluorescence-guided
baseline and the revised algorithm. The latter two share the same preprocessing
and thinning. Manual traces are thresholded at alpha >= 128 and thinned without
repair. Reference coverage uses a 7 x 7 window. Foreground uses 8-connectivity.
Enclosure matching excludes the frame and interiors smaller than 100 square
pixels, uses 4-connected background and requires IoU > 0.50. The primary
junction test uses one-to-one assignment within 5 pixels.

The new output directory receives maps, field_results.csv, group_summary.csv,
junction_contrast.csv, junction_summary.csv and full_field/ with centerline,
topology, area, paired region, small-loop and sensitivity measurements.
The optional --maps argument is for re-scoring a complete previous extraction.
"""
import argparse
from pathlib import Path

from .extract import checked_inputs, extract, METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help="New results directory")
    parser.add_argument("--workers", type=int, default=2, help="Parallel processes, default 2")
    parser.add_argument("--verify-only", action="store_true", help="Check the input files and exit")
    parser.add_argument("--maps", type=Path, help="Optional complete maps directory from an earlier run")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose at least one worker")
    if not args.verify_only and not args.output:
        parser.error("Supply --output or --verify-only")
    if args.output and args.output.exists():
        parser.error("Choose a new output directory, existing results are preserved")
    manifest = checked_inputs()
    if args.verify_only:
        return
    from . import junctions, traces, review
    output = args.output.resolve()
    if args.maps:
        maps = args.maps.resolve()
        required = [maps / method / (m["field_id"]+".png") for m in manifest
                    for method in (*METHODS, "inferred", "pruned_spurs")]
        for path in [maps / "ambiguous.csv", *required]:
            if not path.is_file():
                parser.error(f"Missing extraction output {path}")
    else:
        maps = output / "maps"
    output.mkdir(parents=True, exist_ok=False)
    if not args.maps:
        extract(manifest, maps, args.workers)
    fields = junctions.evaluate(manifest, maps, output, args.workers)
    traces.evaluate(manifest, fields, maps, output/"full_field", args.workers)
    review.build(output, output/"full_field")
    print(f"Evaluation complete. Results in {output}")


if __name__ == "__main__":
    main()

