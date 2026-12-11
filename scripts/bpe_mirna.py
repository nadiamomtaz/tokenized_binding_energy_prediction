#!/usr/bin/env python3
"""Simple BPE-style token merging for miRNA sequences."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import csv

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


def count_candidate_tokens(sequences, min_token_length: int = 2, max_token_length: int = 3) -> Counter:
    """Count all candidate 2- and 3-nt substrings across all sequences."""
    counts = Counter()
    for seq in sequences:
        for start in range(len(seq)):
            for size in range(min_token_length, max_token_length + 1):
                end = start + size
                if end <= len(seq):
                    counts[seq[start:end]] += 1
    return counts


def train_bpe(
    sequences,
    min_freq: int = 5,
    max_merges: int = 20,
    min_token_length: int = 2,
    max_token_length: int = 3,
):
    """Learn the most frequent 2- and 3-nt tokens to merge."""
    counts = count_candidate_tokens(sequences, min_token_length, max_token_length)
    merges = [
        token
        for token, count in sorted(
            counts.items(),
            key=lambda item: (-item[1], -len(item[0]), item[0]),
        )
        if count >= min_freq and min_token_length <= len(token) <= max_token_length
    ]
    return merges[:max_merges]


def apply_bpe(sequence: str, merge_tokens) -> list[str]:
    """Merge a learned token set into a tokenized sequence."""
    tokens = list(sequence)
    for token in sorted(merge_tokens, key=len, reverse=True):
        merged = []
        i = 0
        while i < len(tokens):
            if i <= len(tokens) - len(token):
                window = "".join(tokens[i : i + len(token)])
                if window == token:
                    merged.append(token)
                    i += len(token)
                    continue
            merged.append(tokens[i])
            i += 1
        tokens = merged
    return tokens


def main():
    parser = argparse.ArgumentParser(description="Simple BPE-merging for miRNA sequences.")
    parser.add_argument("--fasta", type=str, default="mature.fa", help="Path to the miRNA FASTA file.")
    parser.add_argument("--output", type=str, default="output.csv", help="Path to the output CSV. ")
    parser.add_argument("--min-freq", type=int, default=5, help="Minimum count for a 2- or 3-nt token to merge.")
    parser.add_argument("--max-merges", type=int, default=20, help="Maximum number of token merges to learn.")
    parser.add_argument("--min-token-length", type=int, default=2, help="Shortest token length to consider.")
    parser.add_argument("--max-token-length", type=int, default=3, help="Longest token length to consider.")
    args = parser.parse_args()

    df = read_fasta_to_df(args.fasta)
    if df.empty:
        raise ValueError(f"No records found in FASTA: {args.fasta}")

    merge_tokens = train_bpe(
        df["sequence"].tolist(),
        min_freq=args.min_freq,
        max_merges=args.max_merges,
        min_token_length=args.min_token_length,
        max_token_length=args.max_token_length,
    )

    df["bpe_tokens"] = df["sequence"].map(lambda s: apply_bpe(s, merge_tokens))
    df["bpe_string"] = df["bpe_tokens"].map(lambda toks: " ".join(toks))

    print(df[["name", "sequence", "bpe_string"]].head())
    print(f"\nLearned merge tokens: {merge_tokens[:20]}")

    df.to_csv(args.output, index=False)
    print(f"\nSaved DataFrame to {args.output}")


if __name__ == "__main__":
    main()
