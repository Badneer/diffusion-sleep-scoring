
#!/bin/bash
#BSUB -J diffusion_sine
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 04:30
#BSUB -o diffusion_%J.out
#BSUB -e diffusion_%J.err

set -e

cd "$HOME/diffusion-sleep-scoring"

module load python3/3.11.11
source .venv/bin/activate

echo "Running on: $(hostname)"
echo "Assigned GPUs: $CUDA_VISIBLE_DEVICES"

python -u main.py --epochs 20000 --samples 10000 --steps 500 --experiment 3 --noisy

echo "Training completed."