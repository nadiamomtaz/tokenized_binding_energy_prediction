#!/usr/bin/env python3
"""Pairwise one-hot encoding for miRNA sequence pairs."""

from __future__ import annotations

import argparse
from itertools import product

import numpy as np
import pandas as pd


def read_fasta_to_df(fasta_path: str) -> pd.DataFrame:
    """Read a FASTA file into a DataFrame with one row per miRNA."""
    rows = []
    name = accession = description = None
    seq_parts = []

    with open(fasta_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    rows.append(
                        {
                            "name": name,
                            "accession": accession,
                            "description": description,
                            "sequence": "".join(seq_parts).upper(),
                        }
                    )
                parts = line[1:].split(maxsplit=2)
                name = parts[0]
                accession = parts[1] if len(parts) > 1 else ""
                description = parts[2] if len(parts) > 2 else ""
                seq_parts = []
            else:
                seq_parts.append(line.upper())

    if name is not None:
        rows.append(
            {
                "name": name,
                "accession": accession,
                "description": description,
                "sequence": "".join(seq_parts).upper(),
            }
        )

    return pd.DataFrame(rows)


def make_pair_map() -> dict[tuple[str, str], int]:
    """Map every possible RNA base pair to a 16-class index."""
    bases = "ACGU"
    return {pair: idx for idx, pair in enumerate(product(bases, repeat=2))}


def encode_pair_matrix(seq_a: str, seq_b: str, pair_length: int = 12) -> np.ndarray:
    """Encode a sequence pair as a 16 x pair_length one-hot matrix."""
    pair_map = make_pair_map()
    matrix = np.zeros((16, pair_length), dtype=np.int8)

    for i in range(pair_length):
        a = seq_a[i] if i < len(seq_a) else "N"
        b = seq_b[i] if i < len(seq_b) else "N"
        col = np.zeros(16, dtype=np.int8)

        if a in "ACGU" and b in "ACGU":
            col[pair_map[(a, b)]] = 1

        matrix[:, i] = col

    return matrix


def make_all_pair_matrices(df: pd.DataFrame, pair_length: int = 12, max_pairs: int = 0) -> pd.DataFrame:
    """Create one 16 x pair_length matrix for every sequence pair, optionally capped."""
    rows = []
    total_pairs = 0

    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if max_pairs > 0 and total_pairs >= max_pairs:
                return pd.DataFrame(rows)

            seq_a = df.iloc[i]["sequence"]
            seq_b = df.iloc[j]["sequence"]
            matrix = encode_pair_matrix(seq_a, seq_b, pair_length=pair_length)
            rows.append(
                {
                    "seq_a": df.iloc[i]["name"],
                    "seq_b": df.iloc[j]["name"],
                    "matrix": matrix.tolist(),
                }
            )
            total_pairs += 1

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="One-hot encode miRNA sequence pairs.")
    parser.add_argument("--fasta", type=str, default="mature.fa", help="Path to the miRNA FASTA file.")
    parser.add_argument("--output", type=str, default="pairwise_onehot.csv", help="CSV file for the encoded pairs.")
    parser.add_argument("--pair-length", type=int, default=12, help="Number of nucleotides per pair to encode.")
    parser.add_argument("--max-pairs", type=int, default=1000, help="Maximum number of sequence pairs to encode; set 0 for unlimited.")
    args = parser.parse_args()

    df = read_fasta_to_df(args.fasta)
    if df.empty:
        raise ValueError(f"No records found in FASTA: {args.fasta}")

    encoded = make_all_pair_matrices(df, pair_length=args.pair_length, max_pairs=args.max_pairs)
    encoded.to_csv(args.output, index=False)

    print(f"Encoded {len(encoded)} sequence pairs into a {16} x {args.pair_length} one-hot matrix.")
    print(f"Seq a: {encoded.iloc[0]['seq_a']}, Seq b: {encoded.iloc[0]['seq_b']}")
    for row in encoded["matrix"]:
        for x in row:
            print(x)
    # print(f"Matrix dimensions: {encoded}")

if __name__ == "__main__":
    main()
