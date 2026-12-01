"""Prepare the seven LTSF CSV datasets using the frozen paper splits."""
import argparse
import json
from pathlib import Path
import numpy as np
from .evaluate import sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    if args.output.exists():
        parser.error("Choose a new output directory")
    specs = json.loads((Path(__file__).parent / "resources/ltsf_protocol.json").read_text())["datasets"]
    # Check all source files before creating output.
    for spec in specs:
        path = args.data_root / spec["csv_file"]
        if sha(path) != spec["csv_sha256"]:
            raise ValueError(f"Dataset bytes differ from the paper: {path}")
    (args.output / "data").mkdir(parents=True)
    entries = []
    for spec in specs:
        frame = pd.read_csv(args.data_root / spec["csv_file"])
        raw = frame.iloc[:, 1:].to_numpy()
        if raw.shape != (spec["csv_rows"], spec["channels"]) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid dataset: {spec['name']}")
        scaler = StandardScaler().fit(raw[:spec["train"][1]])
        values = scaler.transform(raw[:spec["test_targets"][1]]).astype(np.float32)
        relative = "data/" + spec["name"] + ".npy"
        np.save(args.output / relative, values)
        digest = sha(args.output / relative)
        if digest != spec["array_sha256"]:
            raise ValueError(f"Normalized values differ from paper inputs: {spec['name']}")
        np.savez(args.output / "data" / (spec["name"] + "_scaler.npz"),
                 mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_)
        entries.append({**spec, "array_path": relative, "array_shape": list(values.shape),
                        "array_global_start": 0, "array_sha256": digest})
    write_json(args.output / "data_design.json", {"complete": True, "datasets": entries})
    print("Prepared and hash-verified all seven LTSF datasets")


if __name__ == "__main__":
    main()
