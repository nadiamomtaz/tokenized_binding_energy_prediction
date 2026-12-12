#!/usr/bin/env python3
"""Measure scoring time and peak process memory on the same prepared RNA pairs."""
import argparse
import csv
import json
import math
import os
import platform
import random
import resource
from pathlib import Path
from time import perf_counter


def sample_pairs(path, count, seed):
    rng = random.Random(seed)
    sample = []
    with path.open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle, delimiter="\t")):
            pair = row["mirna_sequence"], row["target_sequence"]
            if index < count:
                sample.append(pair)
            else:
                position = rng.randrange(index + 1)
                if position < count:
                    sample[position] = pair
    if not sample:
        raise ValueError("The sequence table is empty.")
    return sample


def initialize(method, checkpoint, threads, mirbind_cache):
    if method == "viennarna":
        import RNA

        def score(pairs):
            return [(RNA.duplexfold(target, mirna).energy,) for mirna, target in pairs]

        return score, RNA.__version__

    if method == "mirbind":
        from importlib.metadata import version
        import pandas as pd
        import tensorflow as tf
        from miRBench.encoder import get_encoder
        from miRBench import predictor as mirbench_predictors

        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        name = "miRBind_Klimentova2022"
        encoder = get_encoder(name)
        if mirbind_cache is not None:
            model_file = mirbind_cache / name / "miRBind.h5"
            if not model_file.is_file():
                raise FileNotFoundError(f"Missing published miRBind weights at {model_file}")
            mirbench_predictors.CACHE_PATH = mirbind_cache
        predictor = mirbench_predictors.get_predictor(name)

        def score(pairs):
            frame = pd.DataFrame(pairs, columns=["noncodingRNA", "target_window"])
            return [(float(value),) for value in predictor(
                encoder(frame, miRNA_col="noncodingRNA", gene_col="target_window"), verbose=0
            )]

        return score, f"miRBench {version('miRBench')}, TensorFlow {tf.__version__}"

    import numpy as np
    import torch
    from evaluate_custom_tokenizers import TokenCNN
    from onehot_mirna_pairs import encode_pair_matrix

    torch.set_num_threads(threads)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["encoding"] != "pairwise":
        raise ValueError("The CNN benchmark expects a pairwise one-hot checkpoint.")
    length = saved["encoder_settings"]["pair_length"]
    model = TokenCNN()
    model.load_state_dict(saved["weights"])
    model.eval()

    @torch.inference_mode()
    def score(pairs):
        encoded = np.stack([encode_pair_matrix(mirna, target, length) for mirna, target in pairs])
        predictions = model(torch.from_numpy(encoded)) * saved["scale"] + saved["mean"]
        return predictions.tolist()

    return score, f"PyTorch {torch.__version__}, {length} positions, epoch {saved['epoch']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("viennarna", "mirbind", "onehot_cnn"), required=True)
    parser.add_argument("--sequences", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--mirbind-cache", type=Path)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.count, args.batch_size, args.threads) < 1:
        parser.error("Count, batch size and threads must be positive.")
    if args.method == "onehot_cnn" and args.checkpoint is None:
        parser.error("Pass --checkpoint for the one-hot CNN.")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                     "TF_NUM_INTRAOP_THREADS"):
        os.environ[variable] = str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    pairs = sample_pairs(args.sequences, args.count, args.seed)
    started = perf_counter()
    score, version = initialize(args.method, args.checkpoint, args.threads, args.mirbind_cache)
    setup = perf_counter() - started
    score(pairs[:args.batch_size])
    predictions = []
    started = perf_counter()
    for start in range(0, len(pairs), args.batch_size):
        predictions.extend(score(pairs[start:start + args.batch_size]))
    elapsed = perf_counter() - started
    if len(predictions) != len(pairs) or not all(
        math.isfinite(value) for row in predictions for value in row
    ):
        raise RuntimeError("Scoring returned missing or non-finite results.")
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() != "Darwin":
        peak_rss *= 1024
    print(json.dumps({
        "method": args.method, "version": version, "platform": platform.platform(),
        "pairs": len(pairs), "sample_seed": args.seed, "batch_size": args.batch_size,
        "threads_requested": args.threads, "setup_seconds": setup,
        "scoring_seconds": elapsed, "pairs_per_second": len(pairs) / elapsed,
        "peak_rss_mib": peak_rss / 1024**2, "outputs_per_pair": len(predictions[0]),
    }))


if __name__ == "__main__":
    main()
