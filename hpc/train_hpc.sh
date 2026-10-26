
#!/bin/bash
#BSUB -J diffusion_test
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 00:15
#BSUB -o diffusion_%J.out
#BSUB -e diffusion_%J.err

set -e

cd "$HOME/diffusion-sleep-scoring"

module load python3/3.11.11
source .venv/bin/activate

echo "Running on: $(hostname)"
echo "Assigned GPUs: $CUDA_VISIBLE_DEVICES"

python -u main.py --epochs 1 --samples 256 --steps 3

echo "Training completed."
