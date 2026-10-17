# Diffusion Sleep Scoring

Minimal, notebook-free implementation of the original score-based diffusion tutorial for the DTU special course on diffusion models for sleep scoring.

**Current scope:** reproduce the tutorial using a 2D manifold (default: noisy square), a variance-preserving SDE, a fully connected noise predictor, training, and reverse-time sampling. This is not yet an EEG sleep-stage classifier.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

For a quick smoke test:

```bash
python main.py --epochs 1 --samples 256 --steps 3
```

Saved figures and the GIF go to `results/` (ignored by Git). The original architecture notes are in `docs/`.

## Generated outputs

- `data.png`: original dataset
- `forward_evolution.png`: eight forward diffusion times
- `training_loss.png`: loss checkpoints
- `score_t_*.png`: learned score fields at four times
- `reverse_evolution.png`: reverse steps and displacement arrows
- `generated_samples.png`: final sampled points
- `diffusion_model_sampling.gif`: animated reverse trajectory (red = original data, blue = samples)

## Structure

- `main.py`: single entry point for the tutorial experiment
- `src/data.py`: original 2D data generation and PyTorch dataset
- `src/sde.py`: ItoSDE and VPSDE
- `src/model.py`: fully connected score/noise network
- `src/train.py`: training loop
- `src/sample.py`: reverse-time SDE sampling
- `src/visualize.py`: forward/reverse plots and animated GIF
- `src/utils.py`: original plot helpers
- `docs/`: original architecture diagrams

## Next steps (not implemented)

Explore different continuous input signals (sine, cosine, square, sawtooth, periodic and nonperiodic) before moving toward EEG. Keep data representation and generation independent from SDE/training code. Decide later whether each example represents a point, a sampled waveform, or a full time window.

## Notes

Defaults retain the tutorial's 10,000 samples, 50 epochs, 128 batch size, VPSDE settings, Adam optimizer, and denoiser/noise-prediction objective. Figures are saved rather than displayed as notebook output. A GIF is saved using Matplotlib and Pillow (no notebook or Celluloid needed).
