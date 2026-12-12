#!/usr/bin/env python3
"""Join miRNA target sites and compare ViennaRNA energy with prediction scores."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import StatisticsError

KEY = ("miRNA", "refseq_id", "gene", "position", "kind")
ENERGY = "Binding Energy (kcal/mol)"
SCORE = "Prediction Score"


def correlation(x, y):
    """Return Pearson's correlation coefficient for two numeric sequences."""
    if len(x) != len(y):
        raise StatisticsError("x and y must have the same number of data points")
    if len(x) < 2:
        raise StatisticsError("at least two data points are required")

    mean_x = math.fsum(x) / len(x)
    mean_y = math.fsum(y) / len(y)
    centered_x = [value - mean_x for value in x]
    centered_y = [value - mean_y for value in y]
    sum_sq_x = math.fsum(value * value for value in centered_x)
    sum_sq_y = math.fsum(value * value for value in centered_y)
    if sum_sq_x == 0 or sum_sq_y == 0:
        raise StatisticsError("at least one of the inputs is constant")

    covariance = math.fsum(
        left * right for left, right in zip(centered_x, centered_y)
    )
    return covariance / math.sqrt(sum_sq_x * sum_sq_y)


def read_rows(path, required):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: malformed TSV row")
            yield {name: value.strip() for name, value in row.items()}


def site_key(row):
    values = tuple(row[column] for column in KEY)
    if not all(values):
        raise ValueError(f"Incomplete site key: {values}")
    return values


def read_labels(path, column):
    labels = {}
    duplicates = 0
    for row in read_rows(path, (*KEY, column)):
        key = site_key(row)
        value = float(row[column])
        if not math.isfinite(value):
            raise ValueError(f"{path}: non-finite {column} for {key}")
        if key in labels:
            if value != labels[key]:
                raise ValueError(f"{path}: conflicting {column} values for {key}")
            duplicates += 1
        labels[key] = value
    return labels, duplicates


def percentiles(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        percentile = 100 * ((start + stop + 1) / 2 - 0.5) / len(order)
        for index in order[start:stop]:
            result[index] = percentile
        start = stop
    return result


def correlations(rows):
    energies = [-energy for energy, _ in rows]
    scores = [score for _, score in rows]
    try:
        return {
            "n": len(rows),
            "pearson_r": correlation(energies, scores),
            "spearman_rho": correlation(percentiles(energies), percentiles(scores)),
        }
    except StatisticsError:
        return {"n": len(rows), "pearson_r": None, "spearman_rho": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirbench")
    parser.add_argument("viennarna")
    parser.add_argument("--out-dir", type=Path, default=Path("comparison"))
    args = parser.parse_args()
    scores, score_duplicates = read_labels(args.mirbench, SCORE)
    energies, energy_duplicates = read_labels(args.viennarna, ENERGY)
    matched = sorted(scores.keys() & energies.keys())
    values = [(energies[key], scores[key]) for key in matched]
    energy_ranks = percentiles([-energy for energy, _ in values])
    score_ranks = percentiles([score for _, score in values])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "matched_scores.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow((*KEY, ENERGY, SCORE, "energy_strength_percentile",
                         "score_percentile", "score_minus_energy_percentile"))
        for key, (energy, score), energy_rank, score_rank in zip(
            matched, values, energy_ranks, score_ranks
        ):
            writer.writerow((*key, energy, score, round(energy_rank, 6),
                             round(score_rank, 6), round(score_rank - energy_rank, 6)))

    with (args.out_dir / "unmatched_sites.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow((*KEY, "present_in"))
        for name, keys in (("mirbench", scores.keys() - energies.keys()),
                           ("viennarna", energies.keys() - scores.keys())):
            writer.writerows((*key, name) for key in sorted(keys))

    by_kind = {}
    for key, value in zip(matched, values):
        by_kind.setdefault(key[-1], []).append(value)
    report = {
        "interpretation": "Correlations use negative energy versus the original score.",
        "only_mirbench": len(scores) - len(matched),
        "only_viennarna": len(energies) - len(matched),
        "exact_duplicate_rows_collapsed": {
            "mirbench": score_duplicates, "viennarna": energy_duplicates
        },
        "overall": correlations(values),
        "by_site_kind": {kind: correlations(rows) for kind, rows in by_kind.items()},
    }
    summary = json.dumps(report, indent=2) + "\n"
    (args.out_dir / "summary.json").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
