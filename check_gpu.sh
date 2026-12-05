#!/bin/bash
#SBATCH --job-name=addition_gpu_check
#SBATCH --partition=STUD
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2070:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=gpu_check_%j.out
#SBATCH --error=gpu_check_%j.err

set -eo pipefail

cd "$HOME/nanoGPT"
source .venv/bin/activate

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

nvidia-smi

srun python -u - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("GPU check failed: CUDA unavailable")

print("Visible GPUs:", torch.cuda.device_count())
assert torch.cuda.device_count() == 1

print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))

x = torch.rand(100, 100, device="cuda")
y = x @ x
torch.cuda.synchronize()

print("Result device:", y.device)
print("Result shape:", tuple(y.shape))
print("GPU CHECK PASSED")
PY
