#!/usr/bin/env python3
"""Reconstruct the common sequence inputs of the original miRBind and ViennaRNA runs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from compare_scores import ENERGY, KEY, SCORE, read_labels

INTERVAL = 20
COMPLEMENT = str.maketrans("ACGU", "UGCA")


def normalize(sequence):
    return sequence.upper().replace("T", "U")


def original_mirnas(path):
    # Both source scripts kept the last line for each human FASTA identifier.
    mirnas = {}
    name = ""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
            elif name.startswith("hsa-"):
                mirnas[name] = line
    return mirnas


def site_sequences(path, by_transcript, mirnas, normalize_input):
    seen = set()
    found = {}
    seeds = {name: sequence[1:8][::-1].translate(COMPLEMENT)
             for name, sequence in mirnas.items()}
    with open(path, encoding="utf-8") as handle:
        next(handle, None)
        for line in handle:
            transcript, _, gene, species, utr = line.rstrip("\n").split("\t")[:5]
            if species != "9606":
                continue
            utr = utr.replace("-", "")
            if normalize_input:
                utr = normalize(utr)
            if (gene, utr) in seen:
                continue
            seen.add((gene, utr))
            for key, index in by_transcript.get((transcript, gene), ()):
                name, _, _, _, kind = key
                seed = utr[index:index + 7]
                observed_kind = "8mer" if utr[index + 7:index + 8] == "A" else "7mer-m8"
                if len(seed) != 7 or seed != seeds.get(name) or kind != observed_kind:
                    continue
                window = utr[max(0, index - INTERVAL):index + 7 + INTERVAL]
                pair = (normalize(mirnas[name]), normalize(window))
                if key in found and found[key] != pair:
                    raise ValueError(f"Multiple sequence pairs fit the same site key: {key}")
                found[key] = pair
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mature", "utr", "mirbench", "viennarna", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.out.resolve() in {path.resolve() for path in
                                  (args.mature, args.utr, args.mirbench, args.viennarna)}:
            raise ValueError("Use a separate output path.")
        scores, _ = read_labels(args.mirbench, SCORE)
        energies, _ = read_labels(args.viennarna, ENERGY)
        matched = sorted(scores.keys() & energies.keys())
        if not matched:
            raise ValueError("The two label files have no shared sites.")
        by_transcript = defaultdict(list)
        for key in matched:
            _, transcript, gene, position, _ = key
            index = int(position) - 1
            if index < 0:
                raise ValueError(f"Expected a one-based position for {key}")
            by_transcript[transcript, gene].append((key, index))

        raw_mirnas = original_mirnas(args.mature)
        normalized = {name: normalize(seq) for name, seq in raw_mirnas.items()}
        bind = site_sequences(args.utr, by_transcript, normalized, normalize_input=True)
        vienna = site_sequences(args.utr, by_transcript, raw_mirnas, normalize_input=False)
        unresolved = [key for key in matched if key not in bind or key not in vienna
                      or bind[key] != vienna[key]]
        if unresolved:
            raise ValueError(f"{len(unresolved)} shared sites lack identical reconstructed inputs "
                             f"for both scripts. First example: {unresolved[0]}. "
                             "Check the original reference files and script revisions.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow((*KEY, "mirna_sequence", "target_sequence"))
            writer.writerows((*key, *bind[key]) for key in matched)
        print(f"Wrote {len(matched)} shared site sequence pairs to {args.out}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
