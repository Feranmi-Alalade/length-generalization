#!/bin/bash
#SBATCH --job-name=addition_main
#SBATCH --partition=STUD
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2070:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:35:00
#SBATCH --array=0-5%1
#SBATCH --no-requeue
#SBATCH --output=addition_main_%A_%a.out
#SBATCH --error=addition_main_%A_%a.err

# Six fixed-budget runs, one GPU allocation at a time.
# Submit after the GPU check passes. Do not tune on official test results.
set -euo pipefail
cd "$HOME/nanoGPT"
source .venv/bin/activate
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# Pair each initialization seed with both training conditions.
seeds=(42 42 123 123 2024 2024)
modes=(fixed shifted fixed shifted fixed shifted)
index="${SLURM_ARRAY_TASK_ID:?Submit using sbatch as a job array}"
if [[ ! "$index" =~ ^[0-5]$ ]]; then
    echo "Unexpected array task: $index" >&2
    exit 1
fi
seed="${seeds[$index]}"
mode="${modes[$index]}"
root="out/main_${SLURM_ARRAY_JOB_ID}"
run_dir="$root/${mode}_seed${seed}"
mkdir -p "$root"

# Refuse to overwrite any existing experimental run.
if [[ -e "$run_dir" ]]; then
    echo "Run directory already exists: $run_dir" >&2
    exit 1
fi

echo "Job: $SLURM_JOB_ID | Array: $SLURM_ARRAY_JOB_ID | Task: $index"
echo "Node: $(hostname) | Commit: $(git rev-parse HEAD)"
echo "Mode: $mode | Seed: $seed | Output: $run_dir"
# Record input/code hashes in job logs for reproducibility.
sha256sum model.py addition_dataset.py train_addition.py evaluate_addition.py \
    config/addition.py data/addition/train.txt data/addition/test_id.txt data/addition/test_ood.txt
nvidia-smi

# Quick runtime guard, not a training pilot.
python -u - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit('Expected exactly one usable CUDA GPU')
x = torch.ones((16, 16), device='cuda')
assert (x @ x).eq(16).all().item(), 'CUDA calculation failed'
print('GPU:', torch.cuda.get_device_name(0))
print('PyTorch:', torch.__version__, '| CUDA build:', torch.version.cuda)
PY

python -u train_addition.py \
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

# Evaluate only the fixed final checkpoint; official tests are not used in training.
python -u evaluate_addition.py \
    --checkpoint "$run_dir/checkpoint.pt" \
    --data-dir data/addition \
    --device cuda \
    --batch-size 128

# Confirm completeness and expected experiment configuration.
python -u - "$run_dir" "$mode" "$seed" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path
root = Path(sys.argv[1])
mode, seed = sys.argv[2], int(sys.argv[3])
config = json.loads((root / 'run_config.json').read_text())
summary = json.loads((root / 'summary.json').read_text())
eval_summary = json.loads((root / 'evaluation/evaluation_summary.json').read_text())
with (root / 'metrics.csv').open() as f:
    final = list(csv.DictReader(f))[-1]
with (root / 'evaluation/accuracy_by_length.csv').open() as f:
    by_length = list(csv.DictReader(f))
with (root / 'evaluation/predictions.csv').open() as f:
    predictions = list(csv.DictReader(f))
assert config['args']['seed'] == eval_summary['seed'] == seed
assert config['args']['position_mode'] == summary['position_mode'] == mode
assert summary['steps'] == eval_summary['step'] == int(final['step']) == 5000
assert summary['parameters'] == eval_summary['parameters'] == 797568
assert summary['examples_seen'] == 640000
assert config['hardware'] == eval_summary['hardware']
assert math.isfinite(float(final['val_loss']))
expected = {('ID', 1): 20, **{('ID', n): 200 for n in range(2, 6)},
            **{('OOD', n): 400 for n in range(6, 11)}}
actual = {(row['split'], int(row['operand_length'])): int(row['examples']) for row in by_length}
assert len(by_length) == 10 and actual == expected
assert len(predictions) == 2820
print(f'COMPLETE: {mode}, seed {seed}, 5000 updates, 2820 test predictions')
print(f'Train + evaluation measured GPU wall time: {summary["gpu_hours"] + eval_summary["gpu_hours"]:.4f} h')
print('Use job-level sacct elapsed time for full GPU allocation accounting.')
PY
