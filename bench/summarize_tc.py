"""Summarize compare_tc output from stdin or multiple 12-round CSV files. Ratios are paired by round."""
import csv
import math
import statistics
import sys


def summarize(rows, rounds=12):
    shapes = {}
    for row in rows:
        shape = tuple(int(row[key]) for key in ("M", "N", "K"))
        paths = shapes.setdefault(shape, {})
        path = row["path"]
        if path == "auto":
            path += "/" + row["selected"]
        samples = paths.setdefault(path, {})
        i = int(row["round"])
        ms = float(row["ms"])
        if i in samples or not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"Invalid sample {shape} {path} round {i}")
        samples[i] = ms
    if not shapes:
        raise ValueError("Empty benchmark")
    print("| M×N×K | Path | Baseline ms | Candidate ms | Paired speedup | Wins |")
    print("|---|---|---:|---:|---:|---:|")
    for shape, paths in shapes.items():
        base = paths.pop("baseline")
        if not paths or set(base) != set(range(rounds)):
            raise ValueError(f"Incomplete baseline or missing candidate {shape}")
        for name, times in paths.items():
            if times.keys() != base.keys():
                raise ValueError(f"Missing pairs for {shape} {name}")
            ratios = [base[i] / times[i] for i in base]
            print(f"| {'×'.join(map(str, shape))} | {name} | "
                  f"{statistics.median(base.values()):.5f} | "
                  f"{statistics.median(times.values()):.5f} | "
                  f"{statistics.median(ratios):.3f}× | "
                  f"{sum(r > 1 for r in ratios)}/{len(ratios)} |")


def files(paths):
    for run, path in enumerate(paths):
        with open(path, newline="") as source:
            for row in csv.DictReader(source):
                row["round"] = 12 * run + int(row["round"])
                yield row


if __name__ == "__main__":
    if len(sys.argv) == 1:
        summarize(csv.DictReader(sys.stdin))
    else:
        summarize(files(sys.argv[1:]), 12 * len(sys.argv[1:]))
