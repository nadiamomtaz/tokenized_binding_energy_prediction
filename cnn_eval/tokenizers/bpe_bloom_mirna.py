#!/usr/bin/env python3
"""Build per-miRNA Bloom-filter presence features on top of the BPE tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .bpe_mirna import apply_bpe, read_fasta_to_df, train_bpe

UNKNOWN_TOKEN = "<UNK>"
MANIFEST_VERSION = 2


class BloomFilter:
    """A small deterministic Bloom filter for string membership queries."""

    def __init__(self, capacity: int, false_positive_rate: float = 0.01) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if not 0 < false_positive_rate < 1:
            raise ValueError("false_positive_rate must be between 0 and 1")

        self.bit_count = max(
            1,
            math.ceil(
                -capacity * math.log(false_positive_rate) / (math.log(2) ** 2)
            ),
        )
        self.hash_count = max(1, round(self.bit_count / capacity * math.log(2)))
        self.bits = bytearray((self.bit_count + 7) // 8)

    def _indices(self, item: str):
        digest = hashlib.blake2b(
            item.encode("utf-8"), digest_size=16, person=b"bpe-bloom-v1"
        ).digest()
        first = int.from_bytes(digest[:8], "little")
        second = int.from_bytes(digest[8:], "little") | 1
        for i in range(self.hash_count):
            yield (first + i * second) % self.bit_count

    def add(self, item: str) -> None:
        for index in self._indices(item):
            self.bits[index // 8] |= 1 << (index % 8)

    def __contains__(self, item: str) -> bool:
        return all(
            self.bits[index // 8] & (1 << (index % 8))
            for index in self._indices(item)
        )


def build_presence_matrix(
    token_sequences: list[list[str]],
    vocabulary: list[str],
    false_positive_rate: float,
) -> list[list[int]]:
    """Query each miRNA's Bloom filter against the shared token vocabulary."""
    vocabulary_set = set(vocabulary)
    matrix = []

    for tokens in token_sequences:
        normalized = [token if token in vocabulary_set else UNKNOWN_TOKEN for token in tokens]
        present_tokens = set(normalized)
        bloom = BloomFilter(max(1, len(present_tokens)), false_positive_rate)
        for token in present_tokens:
            bloom.add(token)
        matrix.append([int(token in bloom) for token in vocabulary])

    return matrix


def save_manifest(
    manifest_path: Path,
    merge_tokens: list[str],
    vocabulary: list[str],
    false_positive_rate: float,
) -> None:
    manifest = {
        "version": MANIFEST_VERSION,
        "merge_tokens": merge_tokens,
        "token_vocabulary": vocabulary,
        "false_positive_rate": false_positive_rate,
        "sequence_scope": "hsa",
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def load_manifest(manifest_path: Path) -> dict:
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("version") != MANIFEST_VERSION:
        raise ValueError(f"Unsupported manifest version in {manifest_path}")
    required = {
        "merge_tokens",
        "token_vocabulary",
        "false_positive_rate",
        "sequence_scope",
    }
    if not required.issubset(manifest):
        raise ValueError(f"Manifest is missing required fields: {manifest_path}")
    if manifest["sequence_scope"] != "hsa":
        raise ValueError(f"Manifest was not fitted on hsa records: {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create BPE-token Bloom-filter features for miRNA sequences."
    )
    parser.add_argument("--fasta", default="mature.fa", help="Input FASTA file.")
    parser.add_argument(
        "--output", type=Path, default=Path("bpe_bloom_features.csv")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("bpe_bloom_manifest.json"),
        help="Save a fitted manifest with --fit, or reuse it for inference.",
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Fit BPE merges and the fixed token vocabulary from this FASTA.",
    )
    parser.add_argument("--min-freq", type=int, default=5)
    parser.add_argument("--max-merges", type=int, default=20)
    parser.add_argument("--false-positive-rate", type=float, default=0.01)
    args = parser.parse_args()

    df = read_fasta_to_df(args.fasta)
    if df.empty:
        raise ValueError(f"No records found in FASTA: {args.fasta}")
    df = df[df["name"].str.startswith("hsa-")].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No hsa- records found in FASTA: {args.fasta}")
    if (df["sequence"].str.len() == 0).any():
        raise ValueError("FASTA contains an empty hsa- sequence")

    if args.fit:
        merge_tokens = train_bpe(
            df["sequence"].tolist(),
            min_freq=args.min_freq,
            max_merges=args.max_merges,
        )
        token_sequences = [
            apply_bpe(sequence, merge_tokens) for sequence in df["sequence"]
        ]
        vocabulary = sorted(
            {token for tokens in token_sequences for token in tokens}
            | {UNKNOWN_TOKEN}
        )
        false_positive_rate = args.false_positive_rate
        BloomFilter(1, false_positive_rate)
        save_manifest(
            args.manifest, merge_tokens, vocabulary, false_positive_rate
        )
    else:
        if not args.manifest.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {args.manifest}. Run once with --fit first."
            )
        manifest = load_manifest(args.manifest)
        merge_tokens = manifest["merge_tokens"]
        vocabulary = manifest["token_vocabulary"]
        false_positive_rate = manifest["false_positive_rate"]
        token_sequences = [
            apply_bpe(sequence, merge_tokens) for sequence in df["sequence"]
        ]

    presence = build_presence_matrix(
        token_sequences, vocabulary, false_positive_rate
    )
    feature_columns = [f"bloom_{index:04d}" for index in range(len(vocabulary))]
    feature_df = pd.DataFrame(presence, columns=feature_columns, dtype="uint8")
    df["bpe_tokens"] = [" ".join(tokens) for tokens in token_sequences]
    df["bpe_string"] = df["bpe_tokens"]
    result = pd.concat([df, feature_df], axis=1)
    result.to_csv(args.output, index=False)

    cnn_tensor = np.asarray(presence, dtype=np.float32)[..., np.newaxis]
    tensor_path = args.output.with_suffix(".npz")
    np.savez_compressed(
        tensor_path,
        X=cnn_tensor,
        names=df["name"].to_numpy(dtype=str),
        token_vocabulary=np.asarray(vocabulary, dtype=str),
    )
    print(f"Saved features to {args.output}")
    print(f"Saved CNN tensor {cnn_tensor.shape} to {tensor_path}")
    print(f"Bloom-filter false-positive target: {false_positive_rate:.3%}")


if __name__ == "__main__":
    main()
