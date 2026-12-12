Full-field validation of TJ centerlines and enclosures

Study units
Each of ten mice contributed one full-field tracing on the original grid. Each group contributed five mice. Four fields (9322-4, 9410-2, 9254-1, 9415-4) also have junction marks. The number before the hyphen in each field identifier is the mouse ID. The manuscript reports descriptive field means and sample standard deviations, except when explicitly pooling counts or using the common set of matched enclosures.

Tables and figures
annotation_qc.csv records field identifiers, source paths and checksums. Per-field metrics for three methods are in per_field.csv. In the method column, zs is thinning of the common mask, baseline is the preceding fluorescence-guided algorithm, and revised is the full revision. Table 6 uses field_means.csv, group All. Table B.1 uses pooled_regions.csv for counts and field_means.csv for field means. Table B.2 uses sensitivity_summary.csv. Figure 10 uses per_field.csv. Figure 11 and Figure C.2 use the fluorescence and scoring masks at the locations in figure_sources.csv. All dimensions and areas are in native pixels and squared pixels. Coordinates are zero-based from the upper left, with x increasing to the right.

Metrics
SDR is reference coverage by the predicted line. Reverse coverage is reported as precision_r*. A suffix r3 means a square window with radius three pixels along each axis. Distances use Euclidean nearest neighbors. Unfiltered beta1 includes every enclosed background component. The main area cutoff is 100 px². The primary alpha threshold is 128 on an 8-bit channel. Primary matching is strictly IoU > 0.50. All scores and relative errors are fractions. Multiply by 100 for percentages.
region_pairs.csv contains each match (TP) once, plus unmatched reference (FN) and predicted (FP) enclosures. Unmatched best IoU values only identify nearby candidates. Merge and split flags are exploratory overlap heuristics. A merge flag requires a prediction to cover at least half of each of at least two reference enclosures, each intersection contributing at least 10% of that prediction. The reverse rule defines a split. review_queue.csv lists unmatched enclosures, flagged events and area differences over 10% for the revised method. other_exterior_fraction is the fraction overlapping frame-connected background on the other map.
common_regions.csv weights each reference region matched by both methods equally. paired_differences.csv and leave_one_out.csv give differences of field means, revised minus comparator. sensitivity.csv contains field-level runs for individual threshold changes. Blank values denote nonapplicable quantities or scores not recomputed at that setting.
small_loop_qc.csv lists the 20 reference loops retained at 100–4,999 px². The area cutoff is exploratory. These loops were interpreted as consistent with early focal junctional dissociation on review of the fluorescence images. The overlap columns indicate whether the centroid fell within a previously marked junction ellipse where available. Neither the area rule nor centroid overlap establishes a temporal sequence. Eighteen of the twenty observations came from one field.

Reproducing the full-field analysis
Run the commands below from the TJ_Skeleton repository root. Use Python 3.12 and a new output directory. The current image and annotation paths are in evaluation/fields.csv.

To verify the archived enclosure counts, overlap scores and area errors with the Python standard library, run
python -B evaluation/results/full_field/check_enclosures.py

To check the input files and rerun the analysis on the public images and annotations, run
python -m pip install -r algorithm/requirements.txt
python -B -m evaluation.run --verify-only
python -B -m evaluation.run --output ../TJ_results --workers 2

Compare the resulting tables in ../TJ_results/full_field/ with the tables in this directory. The main pipeline scores the original images. It does not recreate the controlled perturbations, the separate ablation runs or the historical timing measurements.

To draw Figure 10 from the archived tables, install the packages in evaluation/results/full_field/requirements.txt and run
python -B evaluation/results/full_field/plot_traces.py --results evaluation/results/full_field --out ../TJ_figures

Archive notes
The paths in annotation_qc.csv and settings.json record the original analysis environment. Use field_id to match these records to evaluation/fields.csv. The archived evaluate_manual_skeletons.py and the microscopy panels in plot_traces.py depend on the original directory layout and intermediate image maps. The public repository provides the source images and annotations. Use evaluation.run for the current layout.
