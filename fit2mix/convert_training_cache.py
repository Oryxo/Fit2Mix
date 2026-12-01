"""Convert the exact historical candidate caches to non-pickle NPZ archives.

Only files with the recorded SHA256 digests are deserialized. Raw source data
and teacher predictions are external inputs and are not bundled in this release.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .training_core import sha
from .training_data import save_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--teacher-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    provenance = json.loads((Path(__file__).parent / "resources/training_provenance.json").read_text())
    expected = {Path(name).name: digest for name, digest in provenance["teacher_assets_sha256"].items()}
    for name, digest in expected.items():
        if sha(args.teacher_dir / name) != digest:
            raise ValueError("Teacher input differs from the recorded experiment: " + name)
    for split, digest in provenance["pole_cache_hashes"].items():
        if sha(args.cache_dir / (split + "_pole_cache.pt")) != digest:
            raise ValueError("Candidate cache differs from the recorded experiment: " + split)
    import torch
    args.output.mkdir(parents=True)
    for split, count in (("train", 12000), ("validation", 2200)):
        # Hash-verified original local research caches contain NumPy arrays.
        rows = torch.load(args.cache_dir / (split + "_pole_cache.pt"), map_location="cpu", weights_only=False)
        records = json.loads((args.teacher_dir / (split + "_records.json")).read_text())
        if len(rows) != count or len(records) != count:
            raise ValueError("Historical window count mismatch")
        with np.load(args.teacher_dir / (split + "_teacher.npz"), allow_pickle=False) as values:
            if set(values.files) != {r["key"] for r in records}:
                raise ValueError("Teacher prediction keys differ")
            for i, (row, record) in enumerate(zip(rows, records)):
                if (record["index"] != i or record["source"] != row["source"]
                        or record["horizon"] != row["horizon"]
                        or record["teacher_input_sha256"] != row["history_fingerprint"]):
                    raise ValueError("Teacher/candidate alignment differs")
                teacher = values[record["key"]]
                if teacher.shape != (row["horizon"],) or teacher.dtype != np.float32 or not np.isfinite(teacher).all():
                    raise ValueError("Invalid teacher forecast")
                row["teacher"] = ((teacher.astype(float) - row["center"]) / row["scale"]).astype(np.float32)
        save_records(args.output / (split + ".npz"), rows)
        print(f"Converted and verified {split}: {len(rows)} windows", flush=True)


if __name__ == "__main__":
    main()
