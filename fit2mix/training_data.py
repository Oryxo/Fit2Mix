"""Data-only training caches and preparation from user-supplied source windows."""
import argparse
import json
from pathlib import Path
import numpy as np

ARRAY_KEYS = ("features", "prior", "states", "target", "target_mask", "route_summary", "teacher")


def save_records(path, records):
    arrays, metadata = {}, []
    for i, row in enumerate(records):
        metadata.append({"source": str(row["source"]), "reference_error": float(row["reference_error"])})
        for key in ARRAY_KEYS:
            if key in row:
                arrays[f"{i:06d}/{key}"] = np.asarray(row[key])
    arrays["metadata"] = np.array(json.dumps({"format": "fit2mix_training_v1", "rows": metadata}))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


def load_records(path, require_teacher=False):
    rows = []
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        if meta["format"] != "fit2mix_training_v1" or not meta["rows"]:
            raise ValueError("Invalid or empty training archive")
        for i, info in enumerate(meta["rows"]):
            row = dict(info)
            for key in ARRAY_KEYS:
                name = f"{i:06d}/{key}"
                if name in archive:
                    row[key] = archive[name]
            h, s = len(row["target"]), len(row["prior"])
            shapes = {"features": (s, 23), "prior": (s,), "states": (h, s),
                      "target": (h,), "target_mask": (h,), "route_summary": (8,)}
            if require_teacher or "teacher" in row:
                shapes["teacher"] = (h,)
            if not 1 <= s <= 34 or h < 1:
                raise ValueError("Invalid horizon or state count")
            for key, shape in shapes.items():
                value = row[key]
                dtype = np.bool_ if key == "target_mask" else np.float32
                if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                    raise ValueError(f"Invalid {key} in row {i}")
            if not row["target_mask"].any() or not np.isfinite(row["reference_error"]) or row["reference_error"] < 0:
                raise ValueError("Each window needs observed targets and a nonnegative fixed reference error")
            if np.any(row["prior"] < 0) or not np.isclose(row["prior"].sum(), 1., atol=1e-5):
                raise ValueError("Invalid candidate prior")
            rows.append(row)
    return rows


def prepare_windows(input_path, output_path):
    from . import Fit2Mix
    from ._runtime.expert_portfolio_v18_numpy import structure_summary
    bank = Fit2Mix().original_bank
    rows = []
    with Path(input_path).open() as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            x = np.asarray(record["history"], dtype=np.float32)
            y = np.asarray(record["target"], dtype=np.float32)
            if x.ndim != 1 or y.ndim != 1 or not np.isfinite(x).any() or not np.isfinite(y).any():
                raise ValueError("Source windows need finite observations and targets")
            finite = x[np.isfinite(x)]
            center, spread = float(finite.mean()), float(finite.std())
            scale = max(spread, abs(center) * 1e-5, 1e-4) if spread > 1e-8 else 1.
            output = bank.generate(x[-3072:], len(y), int(record.get("seasonality", 1)))
            mask = np.isfinite(y)
            # The reference is fixed per window; its log is an additive loss
            # constant. Supplying the historical value preserves logged scores.
            reference = float(record.get("reference_error", np.abs(y[mask] - finite[-1]).mean() / scale))
            row = dict(source=record["source"], reference_error=reference,
                       features=output.features.astype(np.float32), prior=output.weights.astype(np.float32),
                       states=((output.states - center) / scale).astype(np.float32),
                       target=np.nan_to_num((y - center) / scale).astype(np.float32), target_mask=mask,
                       route_summary=structure_summary(output.features))
            if "teacher" in record:
                teacher = np.asarray(record["teacher"], dtype=np.float32)
                if teacher.shape != y.shape or not np.isfinite(teacher).all():
                    raise ValueError("Teacher must be a finite forecast of the same horizon")
                row["teacher"] = ((teacher.astype(float) - center) / scale).astype(np.float32)
            rows.append(row)
    if not rows:
        raise ValueError("No source windows found")
    save_records(output_path, rows)
    load_records(output_path)
    print(f"Prepared {len(rows)} source windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare_windows(args.windows, args.output)


if __name__ == "__main__":
    main()
