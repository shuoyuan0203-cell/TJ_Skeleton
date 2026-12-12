"""Field-level morphology and pooled junction scores."""
from statistics import mean, stdev

MORPHOLOGY = (
    "branches", "mean_branch_length_px", "mean_straightness", "mean_tortuosity",
    "revised_enclosures",
)
GROUPS = ("Normal", "Pathological")


def summarize(fields):
    if {r["analysis_group"] for r in fields} != set(GROUPS):
        raise ValueError("Expected the Normal and Pathological analysis groups.")
    ids = [r["field_id"] for r in fields]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate field IDs.")
    summaries = []
    for name in GROUPS:
        members = [r for r in fields if r["analysis_group"] == name]
        annotated = [r for r in members if r["annotated"] == "1"]
        summary = {
            "analysis_group": name, "fields": len(members),
            "specimen_codes": len({r["specimen_code"] for r in members}),
            "annotated_fields": len(annotated),
            "annotated_specimen_codes": len({r["specimen_code"] for r in annotated}),
            "reference_junctions": sum(int(r["ref_n"]) for r in annotated),
        }
        for measure in MORPHOLOGY:
            values = [float(r[measure]) for r in members]
            summary[measure+"_mean"] = mean(values)
            summary[measure+"_sd"] = stdev(values)
        components = [int(r["revised_components"]) for r in members]
        summary["revised_components_min"] = min(components)
        summary["revised_components_max"] = max(components)
        for method in ("zs", "baseline", "revised"):
            tp, fp, fn = (sum(int(r[f"{method}_5_{key}"]) for r in annotated) for key in ("tp", "fp", "fn"))
            summary.update({
                f"{method}_5_tp": tp, f"{method}_5_fp": fp, f"{method}_5_fn": fn,
                f"{method}_5_precision": tp / (tp + fp), f"{method}_5_recall": tp / (tp + fn),
                f"{method}_5_f1": 2 * tp / (2 * tp + fp + fn),
            })
        summaries.append(summary)
    return summaries
