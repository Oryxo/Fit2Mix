"""Summarize LTSF or GIFT point results without changing task weights."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def summarize(path, benchmark, reference=None):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    key = "task_id" if rows and "task_id" in rows[0] else "dataset"
    indexed = {r[key]: r for r in rows}
    expected = 28 if benchmark == "ltsf" else 97
    if len(rows) != len(indexed) or len(rows) != expected:
        raise ValueError(f"Expected exactly {expected} distinct tasks")
    result = {"benchmark": benchmark, "tasks": len(rows)}
    if "cohort" in rows[0]:
        cohorts = {r["cohort"] for r in rows}
        if len(cohorts) != 1:
            raise ValueError("Mixed full/sample results")
        result["cohort"] = next(iter(cohorts))
    if benchmark == "gift":
        if reference is None:
            raise ValueError("GIFT requires --reference seasonal_naive.csv")
        with Path(reference).open() as f:
            ref_rows = list(csv.DictReader(f))
        ref = {r["dataset"]: r for r in ref_rows}
        if len(ref_rows) != len(ref) or set(ref) != set(indexed):
            raise ValueError("Task sets differ from Seasonal Naive reference")
        for metric in ("MASE", "MAE", "MSE"):
            official = "eval_metrics/" + metric + ("[mean]" if metric == "MSE" else "[0.5]")
            name = metric.lower() if metric.lower() in rows[0] else official
            ref_name = metric.lower() if metric.lower() in ref_rows[0] else official
            ratios = np.array([float(indexed[k][name]) / float(ref[k][ref_name]) for k in sorted(indexed)])
            if not np.isfinite(ratios).all() or np.any(ratios <= 0):
                raise ValueError("Geometric ratios require finite positive task scores")
            result["normalized_" + metric] = float(np.exp(np.log(ratios).mean()))
    else:
        for metric in ("mse", "mae"):
            values = np.array([float(r[metric]) for r in rows])
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError("Invalid task scores")
            result["mean_" + metric] = float(values.mean())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("ltsf", "gift"), required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.results, args.benchmark, args.reference), indent=2))


if __name__ == "__main__":
    main()
