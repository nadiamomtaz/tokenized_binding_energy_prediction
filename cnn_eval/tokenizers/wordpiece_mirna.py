#!/usr/bin/env python3
"""Train and apply a WordPiece tokenizer to miRNA FASTA sequences."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd

from .bpe_mirna import read_fasta_to_df

UNKNOWN_TOKEN = "[UNK]"
CONTINUATION_PREFIX = "##"
MANIFEST_VERSION = 1


def _token_body(token: str) -> str:
    return token[len(CONTINUATION_PREFIX) :] if token.startswith(CONTINUATION_PREFIX) else token


def _initial_pieces(sequence: str) -> list[str]:
    if not sequence:
        return []
    return [sequence[0], *(CONTINUATION_PREFIX + char for char in sequence[1:])]


def _merge_in_sequence(
    pieces: list[str], pair: tuple[str, str], merged_token: str
) -> list[str]:
    merged = []
    i = 0
    while i < len(pieces):
        if (
            i + 1 < len(pieces)
            and (_token_body(pieces[i]), _token_body(pieces[i + 1])) == pair
        ):
            prefix = (
                CONTINUATION_PREFIX
                if pieces[i].startswith(CONTINUATION_PREFIX)
                else ""
            )
            merged.append(prefix + merged_token)
            i += 2
        else:
            merged.append(pieces[i])
            i += 1
    return merged


def train_wordpiece(
    sequences: list[str],
    vocab_size: int = 32,
    min_frequency: int = 5,
    max_token_length: int = 8,
) -> list[str]:
    """Learn a WordPiece vocabulary using likelihood-scored pair merges."""
    if vocab_size < 1:
        raise ValueError("vocab_size must be at least 1")
    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1")
    if max_token_length < 1:
        raise ValueError("max_token_length must be at least 1")
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError("sequences must contain at least one non-empty sequence")

    alphabet = sorted(set("".join(sequences)))
    initial_vocabulary = {
        UNKNOWN_TOKEN,
        *alphabet,
        *(CONTINUATION_PREFIX + char for char in alphabet),
    }
    if vocab_size < len(initial_vocabulary):
        raise ValueError(
            f"vocab_size must be at least {len(initial_vocabulary)} for "
            "the observed RNA alphabet and [UNK]"
        )

    pieces_by_sequence = [_initial_pieces(sequence) for sequence in sequences]
    vocabulary = set(initial_vocabulary)
    learned_tokens = []
    learned_bodies = set()

    while len(vocabulary) + 2 <= vocab_size:
        # RNA is continuous, so score the same subword across start/continuation roles.
        token_counts = Counter(
            _token_body(token) for pieces in pieces_by_sequence for token in pieces
        )
        pair_counts = Counter(
            (_token_body(left), _token_body(right))
            for pieces in pieces_by_sequence
            for left, right in zip(pieces, pieces[1:])
        )

        candidates = []
        for (left, right), frequency in pair_counts.items():
            if frequency < min_frequency:
                continue
            merged_body = left + right
            if (
                merged_body in learned_bodies
                or len(merged_body) > max_token_length
            ):
                continue
            score = frequency / (token_counts[left] * token_counts[right])
            candidates.append((score, frequency, merged_body, (left, right)))

        if not candidates:
            break

        _, _, merged_body, pair = min(
            candidates,
            key=lambda item: (-item[0], -item[1], item[2], item[3]),
        )
        vocabulary.update((merged_body, CONTINUATION_PREFIX + merged_body))
        learned_tokens.extend((merged_body, CONTINUATION_PREFIX + merged_body))
        learned_bodies.add(merged_body)
        pieces_by_sequence = [
            _merge_in_sequence(pieces, pair, merged_body)
            for pieces in pieces_by_sequence
        ]

    return [
        UNKNOWN_TOKEN,
        *sorted(initial_vocabulary - {UNKNOWN_TOKEN}),
        *learned_tokens,
    ]


def encode_wordpiece(
    sequence: str, vocabulary: list[str], max_token_length: int = 8
) -> list[str]:
    """Segment an RNA sequence by greedy longest match, using [UNK] per unknown base."""
    vocab = set(vocabulary)
    tokens = []
    start = 0

    while start < len(sequence):
        longest_match = None
        limit = min(len(sequence), start + max_token_length)
        for end in range(limit, start, -1):
            body = sequence[start:end]
            candidate = body if start == 0 else CONTINUATION_PREFIX + body
            if candidate in vocab:
                longest_match = candidate
                start = end
                break

        if longest_match is None:
            tokens.append(UNKNOWN_TOKEN)
            start += 1
        else:
            tokens.append(longest_match)

    return tokens


def load_manifest(manifest_path: Path) -> dict:
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("version") != MANIFEST_VERSION:
        raise ValueError(f"Unsupported manifest version in {manifest_path}")
    required = {"vocabulary", "max_token_length"}
    if not required.issubset(manifest):
        raise ValueError(f"Manifest is missing required fields: {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train/apply a WordPiece tokenizer for miRNA sequences."
    )
    parser.add_argument("--fasta", default="mature.fa", help="Input FASTA file.")
    parser.add_argument(
        "--output", type=Path, default=Path("wordpiece_output.csv")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("wordpiece_manifest.json"),
        help="Save a vocabulary with --fit, or reuse it for inference.",
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Learn a vocabulary from this FASTA and save it to the manifest.",
    )
    parser.add_argument(
        "--all-records",
        action="store_true",
        help="Use every FASTA record instead of only hsa- records.",
    )
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--min-frequency", type=int, default=5)
    parser.add_argument("--max-token-length", type=int, default=8)
    args = parser.parse_args()

    df = read_fasta_to_df(args.fasta)
    if df.empty:
        raise ValueError(f"No records found in FASTA: {args.fasta}")
    if not args.all_records:
        df = df[df["name"].str.startswith("hsa-")].copy()
        if df.empty:
            raise ValueError(f"No hsa- records found in FASTA: {args.fasta}")

    df["sequence"] = df["sequence"].str.replace("T", "U", regex=False)
    if (df["sequence"].str.len() == 0).any():
        raise ValueError("FASTA contains an empty sequence")

    if args.fit:
        vocabulary = train_wordpiece(
            df["sequence"].tolist(),
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            max_token_length=args.max_token_length,
        )
        manifest = {
            "version": MANIFEST_VERSION,
            "vocabulary": vocabulary,
            "vocab_size": len(vocabulary),
            "min_frequency": args.min_frequency,
            "max_token_length": args.max_token_length,
            "sequence_scope": "all" if args.all_records else "hsa",
        }
        with args.manifest.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
    else:
        if not args.manifest.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {args.manifest}. Run once with --fit first."
            )
        manifest = load_manifest(args.manifest)
        vocabulary = manifest["vocabulary"]

    max_token_length = manifest["max_token_length"]
    token_lists = [
        encode_wordpiece(sequence, vocabulary, max_token_length)
        for sequence in df["sequence"]
    ]
    df["wordpiece_tokens"] = [json.dumps(tokens) for tokens in token_lists]
    df["wordpiece_string"] = [" ".join(tokens) for tokens in token_lists]
    df.to_csv(args.output, index=False)

    print(df[["name", "sequence", "wordpiece_string"]].head())
    print(f"\nVocabulary size: {len(vocabulary)}")
    print(f"Saved vocabulary to {args.manifest}")
    print(f"Saved tokenized sequences to {args.output}")


if __name__ == "__main__":
    main()
