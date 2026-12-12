# Tokenized Binding Energy Prediction

Scripts for finding miRNA target sites, comparing miRBench scores with ViennaRNA binding energies, reconstructing sequence pairs, and evaluating CNN encodings.

## Requirements

Use **Python 3.10 or newer**.

Install the general dependencies:

```bash
python -m pip install numpy pandas torch ViennaRNA
```

- **NumPy** and **pandas** are used by tokenizer and feature-generation scripts.
- **PyTorch** is used by CNN training and evaluation scripts.
- **ViennaRNA** provides the `RNA` Python module used for energy calculations.
- **miRBench** is required by `scripts/mirbench.py` and for `benchmarking.py --method mirbind`. Install it using the instructions for the miRBench source/version used in this project; this repository does not specify or pin it.
- **TensorFlow** is required for `benchmarking.py --method mirbind`; install it separately from the general dependencies above.

## Input data

The scripts expect data files in the current working directory unless paths are supplied as arguments:

- `mature.fa` — miRNA sequences in FASTA format.
- `UTR_Sequences.txt` — tab-separated UTR data. Extract `UTR_Sequences.txt.zip` before running the scoring scripts.
- miRBench and ViennaRNA label files — tab-separated results with site-key columns `miRNA`, `refseq_id`, `gene`, `position`, and `kind`, plus the relevant score column.

Run commands from the repository root unless noted otherwise.

## Scripts

### Scoring and sequence preparation

- [scripts/mirbench.py](scripts/mirbench.py) — scans human UTR sequences for candidate seed matches and scores them with miRBench. Reads `mature.fa` and `UTR_Sequences.txt`; writes `output.txt`. Requires miRBench.
- [scripts/viennarna_calc.py](scripts/viennarna_calc.py) — calculates duplex binding energies for candidate sites with ViennaRNA. Reads the same input filenames and also writes `output.txt`.
- [scripts/compare_scores.py](scripts/compare_scores.py) — matches the two label files by site key, writes matched and unmatched site tables, and reports correlations.
- [scripts/prepare_sequences.py](scripts/prepare_sequences.py) — reconstructs paired miRNA and target-window sequences for sites present in both label files. Writes a TSV for CNN training.

Both scoring scripts write to `output.txt`. Rename or move the first result before running the second so it is not overwritten:

```bash
python scripts/mirbench.py
mv output.txt mirbench_output.txt

python scripts/viennarna_calc.py
mv output.txt viennarna_output.txt
```

Compare the label files and reconstruct the paired sequences:

```bash
python scripts/compare_scores.py mirbench_output.txt viennarna_output.txt \
  --out-dir comparison

python scripts/prepare_sequences.py \
  --mature mature.fa \
  --utr UTR_Sequences.txt \
  --mirbench mirbench_output.txt \
  --viennarna viennarna_output.txt \
  --out site_sequences.tsv
```

The target sequence is a window around the binding site, not the full mRNA.

### CNN training and evaluation

- [scripts/rna_cnn.py](scripts/rna_cnn.py) — trains a two-output CNN using per-nucleotide IDs for both miRNA and target sequences; also supports prediction with a saved model.
- [scripts/evaluate_custom_tokenizers.py](scripts/evaluate_custom_tokenizers.py) — evaluates BPE, pairwise one-hot, WordPiece, and BPE Bloom encodings against the labels.

Train the per-nucleotide CNN:

```bash
python scripts/rna_cnn.py train \
  --mirbench mirbench_output.txt \
  --viennarna viennarna_output.txt \
  --sequences site_sequences.tsv \
  --model models/rna_cnn.pt
```

Predict from a single pair of raw sequences:

```bash
python scripts/rna_cnn.py predict \
  --model models/rna_cnn.pt \
  --mirna ACGUACGU \
  --target UGCACGUA
```

The custom-tokenizer evaluator supports `bpe`, `pairwise`, `both`, `wordpiece`, `bpe_bloom`, and `new` encodings. `both` runs pairwise one-hot and BPE; `new` runs BPE Bloom and WordPiece.

```bash
python scripts/evaluate_custom_tokenizers.py \
  --mirbench mirbench_output.txt \
  --viennarna viennarna_output.txt \
  --sequences site_sequences.tsv \
  --out-dir all_tokenizer_evaluation \
  --encoding both \
  --earlystop 5
```

The custom evaluator learns BPE merges from training-split miRNA sequences and applies those merges to both the miRNA and target-window sequences. Its data split is by gene. The standalone CNN also accepts `--group-by refseq_id` or `--group-by miRNA`.

### Runtime and memory benchmarking

- [scripts/benchmarking.py](scripts/benchmarking.py) — benchmarks scoring time and peak process memory for ViennaRNA, miRBench, or a trained pairwise one-hot CNN, using the same prepared sequence pairs.

The script samples up to 5,000 pairs by default from the sequence TSV. It reports setup time separately from scoring time, throughput, and peak RSS. The sample is reproducible with `--seed`.

To benchmark ViennaRNA:

```bash
python scripts/benchmarking.py \
  --method viennarna \
  --sequences site_sequences.tsv
```

To benchmark miRBind:

```bash
python scripts/benchmarking.py \
  --method mirbind \
  --sequences site_sequences.tsv
```

To benchmark the one-hot CNN, first train and save the pairwise model:

```bash
python scripts/evaluate_custom_tokenizers.py \
  --mirbench mirbench_output.txt \
  --viennarna viennarna_output.txt \
  --sequences site_sequences.tsv \
  --out-dir all_tokenizer_evaluation \
  --encoding pairwise \
  --save-models
  ```

Then pass its checkpoint to the benchmark:

```bash
python scripts/benchmarking.py \
  --method onehot_cnn \
  --sequences site_sequences.tsv \
  --checkpoint all_tokenizer_evaluation/pairwise.pt
```

### Standalone tokenizers and feature generation

- [scripts/bpe_mirna.py](scripts/bpe_mirna.py) — learns up to 20 frequent 2- and 3-nucleotide merge tokens from a FASTA file and writes tokenized sequences to CSV. This is a simplified BPE-style tokenizer.
- [scripts/wordpiece_mirna.py](scripts/wordpiece_mirna.py) — fits or reuses a WordPiece vocabulary and writes tokenized sequences to CSV. By default, it uses FASTA records whose names start with `hsa-`; use `--all-records` to include all records.
- [scripts/bpe_bloom_mirna.py](scripts/bpe_bloom_mirna.py) — creates BPE-token Bloom-filter presence features for human miRNAs and saves a CSV and compressed NumPy tensor.
- [scripts/onehot_mirna_pairs.py](scripts/onehot_mirna_pairs.py) — creates pairwise one-hot matrices for pairs of sequences in a FASTA file. This standalone script pairs FASTA records with each other; it does not build the miRNA–target pairs used by the CNN evaluator.

Examples:

```bash
python scripts/bpe_mirna.py \
  --fasta mature.fa \
  --output bpe_tokens.csv

python scripts/wordpiece_mirna.py \
  --fasta mature.fa \
  --fit \
  --manifest wordpiece_manifest.json \
  --output wordpiece.csv

python scripts/bpe_bloom_mirna.py \
  --fasta mature.fa \
  --fit \
  --manifest bpe_bloom_manifest.json \
  --output bpe_bloom.csv

python scripts/onehot_mirna_pairs.py \
  --fasta mature.fa \
  --output pairwise_onehot.csv
```

For WordPiece and BPE Bloom, omit `--fit` on later runs to reuse the saved manifest. Run any script with `--help` to see its available options.

## Outputs

Typical outputs include label TSVs, reconstructed sequence-pair TSVs, CNN model checkpoints and metric JSON files, tokenizer CSVs, manifests, and NumPy `.npz` tensors. Generated files are written to the paths specified on the command line or to the defaults shown by each script's `--help`.