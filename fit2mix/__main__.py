"""Forecast numeric CSV columns with the bundled paper weights."""
import argparse
import csv
from pathlib import Path
import numpy as np
from . import Fit2Mix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--columns", required=True, help="Comma-separated numeric column names")
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--seasonality", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new file")
    names = [n.strip() for n in args.columns.split(",")]
    if not all(names) or len(set(names)) != len(names):
        parser.error("Column names must be nonempty and distinct")
    with args.input.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(names).issubset(reader.fieldnames or []):
            parser.error("Requested columns are missing from the CSV header")
        rows = [[float(row[n]) if row[n].strip() else np.nan for n in names]
                for row in reader]
    if not rows:
        parser.error("Input CSV has no observations")
    result = Fit2Mix().predict_channels(rows, args.horizon, args.seasonality)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(result)
    print(f"Saved {result.shape[0]} forecast steps for {result.shape[1]} columns to {args.output}")


if __name__ == "__main__":
    main()
