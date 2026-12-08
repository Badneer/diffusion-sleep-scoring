#!/bin/bash
#BSUB -J sleepyrat_EEG1
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 04:30
#BSUB -o sleepyrat_%J.out
#BSUB -e sleepyrat_%J.err

set -euo pipefail

cd "$HOME/diffusion-sleep-scoring"

module load python3/3.11.11
source .venv/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "Running on: $(hostname)"
echo "Assigned GPUs: ${CUDA_VISIBLE_DEVICES:-not set}"

python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable in this environment'; print('GPU:', torch.cuda.get_device_name(0))"

python -u main.py \
    --experiment 7 \
    --channel EEG1 \
    --epochs 100 \
    --steps 500

echo "Training and generation completed."