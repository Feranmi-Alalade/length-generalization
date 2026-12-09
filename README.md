# Length Generalization of a Small Transformer on Integer Addition

This repository investigates the effect of Random Absolute
Positional Offsets (RAPO) on length generalization in a
decoder-only Transformer trained on integer addition.

Two conditions are compared: a baseline with fixed absolute
positions and RAPO with randomized positional offsets during
training, under identical architecture, data and training budgets.

The research hypothesis, experimental findings and interpretation
are provided separately in the research notes and presentation.

## Repository Structure

```text
length-generalization/
├── model.py
├── addition_dataset.py
├── train_addition.py
├── evaluate_addition.py
├── make_addition_data.py
├── main_experiments.sh
├── check_gpu.sh
├── position_offsets.patch
├── addition_main_415589_combined.out
├── requirements.txt
├── config/
│   └── addition.py
├── data/
│   └── addition/
│       ├── train.txt
│       ├── test_id.txt
│       └── test_ood.txt
├── results/
│   └── main_415589/
│       ├── fixed_seed42/
│       ├── fixed_seed123/
│       ├── fixed_seed2024/
│       ├── shifted_seed42/
│       ├── shifted_seed123/
│       └── shifted_seed2024/
├── LICENSE
└── README.md
```

The structure above highlights the research-specific files.
Other files inherited from nanoGPT are retained.

| File | Description |
|---|---|
| `model.py` | Transformer with explicit positional index support |
| `addition_dataset.py` | Tokenization, answer masking and batch padding |
| `train_addition.py` | Training for both experimental conditions |
| `evaluate_addition.py` | Greedy generation and evaluation |
| `config/addition.py` | Shared model configuration |
| `make_addition_data.py` | Synthetic dataset generator |
| `main_experiments.sh` | SLURM script for all six experiments |
| `check_gpu.sh` | GPU compatibility check |
| `position_offsets.patch` | Record of positional offset modifications |
| `requirements.txt` | Python dependency for the arithmetic experiments |
| `results/main_415589/` | Original metrics, configurations and predictions from all six runs |
| `addition_main_415589_combined.out` | Combined SLURM execution logs for all six experimental runs, including hardware specifications, training progress, validation losses, evaluation results, runtime and reproducibility information |

## Installation

Clone the repository:

```bash
git clone https://github.com/Feranmi-Alalade/length-generalization.git
cd length-generalization
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the required dependency:

```bash
pip install -r requirements.txt
```

If necessary, install a CUDA-enabled PyTorch build appropriate
for your GPU using the official installation instructions:

https://pytorch.org/get-started/locally/

The original experiments used:

- NVIDIA RTX PRO 6000 Blackwell Max-Q GPU
- PyTorch 2.15.0+cu132
- CUDA 13.2

Verify CUDA availability:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## Dataset

The generated datasets are already included in `data/addition/`.

To regenerate them using the supplied deterministic generator:

```bash
python make_addition_data.py --out data/addition --seed 0
```

The internal training and validation split is created
automatically by the training script.

## Reproducing the Experiments

Both experimental conditions are implemented in
`train_addition.py`:

- `--position-mode fixed`: Baseline.
- `--position-mode shifted`: RAPO.

The positional offset modifications are already incorporated
into the source code. There is no need to apply
`position_offsets.patch` again.

### Train and Evaluate All Six Runs

Execute the following commands from the repository root.
The experiments run sequentially on a single CUDA GPU.

```bash
set -e

for seed in 42 123 2024; do
    for mode in fixed shifted; do

        run_dir="out/reproduction/${mode}_seed${seed}"

        python train_addition.py \
            --data data/addition/train.txt \
            --out-dir "$run_dir" \
            --seed "$seed" \
            --position-mode "$mode" \
            --device cuda \
            --batch-size 128 \
            --max-steps 5000 \
            --warmup-steps 200 \
            --lr 0.001 \
            --min-lr 0.0001 \
            --weight-decay 0.01 \
            --grad-clip 1.0 \
            --log-every 100 \
            --eval-every 500 \
            --val-fraction 0.05

        python evaluate_addition.py \
            --checkpoint "$run_dir/checkpoint.pt" \
            --data-dir data/addition \
            --device cuda \
            --batch-size 128

    done
done
```

Use a new output directory when repeating experiments.
The scripts prevent accidental overwriting of existing runs.

### SLURM Cluster

Alternatively, the original experiments can be reproduced
using the provided SLURM script:

```bash
sbatch main_experiments.sh
```

Adapt the partition, repository path and virtual environment
activation in the script to your cluster configuration
before submission.

## Experiment Outputs

The original experimental results for all six runs are
available in `results/main_415589/`.

Each run contains the following files:

```text
results/main_415589/<mode>_seed<seed>/
├── run_config.json
├── metrics.csv
├── summary.json
└── evaluation/
    ├── predictions.csv
    ├── accuracy_by_length.csv
    └── evaluation_summary.json
```

| Output | Description |
|---|---|
| `run_config.json` | Experimental configuration |
| `metrics.csv` | Training and validation metrics |
| `summary.json` | Training summary and runtime |
| `predictions.csv` | Individual test predictions |
| `accuracy_by_length.csv` | Exact-match accuracy and missing EOS counts |
| `evaluation_summary.json` | ID and OOD evaluation summaries |

The combined execution logs are available in
`addition_main_415589_combined.out`.

Reproducing the experiments generates new outputs in
`out/reproduction/`, including the trained model checkpoints
(`checkpoint.pt`).

Model checkpoints are not included in the repository but can
be recreated using the provided reproduction commands.



## Acknowledgements

The implementation is adapted from Andrej Karpathy's nanoGPT:

https://github.com/karpathy/nanoGPT

The positional randomization intervention is motivated by
Zhou et al. (2024):

https://arxiv.org/abs/2310.16028

The synthetic arithmetic dataset generator was provided
as part of the research assignment.

## License

The original nanoGPT MIT license is retained.