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

Waveform experiments 3-6 now sample an independent amplitude per signal from
`Uniform(0.5, 1.5)`, before adding data noise. Each signal also gets an independent
continuous frequency from `Uniform(1, 3)` cycles per waveform, shared across all
three families. Edit `SIGNAL_FREQUENCY_MIN/MAX` at the top of `src/data.py` to
change the shared frequency range, and each family's `*_SIGNAL_AMPLITUDE_MIN/MAX`
to change its amplitude range. Equal bounds give a fixed value. Random phase
and data-noise standard deviation are unchanged. Geometry experiments 0-2 are unaffected.

```bash
python main.py --experiment 6 --samples 5000 --epochs 3000 --steps 500 --noisy
```

The config records the frequency distribution in `dataset.signals[*].frequency`,
and the amplitude distribution, range, per-waveform sampling and
application before noise in `dataset.signals[*].amplitude`. These values come
from each waveform function's actual bounds, including when the mixed dataset
uses different bounds per waveform family. When reconstructing an archived
dataset, use the waveform definitions recorded for that run.

Both training and validation MSE curves are measured after each epoch using the
same final weights, `model.eval()`, and `torch.no_grad()`. Each split uses the same
sample-weighted mean MSE and fresh random diffusion times and Gaussian noise.
Optimization itself still runs in `model.train()`; its batch losses are not the
plotted training curve. Older runs recorded training losses during optimization,
so their training curves use a different measurement procedure.

## Rolling training checkpoints and resume

Every 1,000 completed epochs and at normal completion, training atomically
replaces `training_checkpoint.pt` in the run folder. This contains the latest
model, optimizer, completed epoch, target epoch count, loss histories, best-model
weights, data/split fingerprints, SDE/run settings, and Torch/DataLoader random
states. The separate `model_<run>.pt` remains the best-validation model used for
sampling. The initial config is written before training, then updated on completion.

Resume in the same run folder:

```bash
python main.py --resume results/<run>/training_checkpoint.pt
python main.py --resume results/<run>/training_checkpoint.pt --epochs 5000
```

`--epochs` is the total target: epoch 2,000 resumes at 2,001. Without this option,
the saved target is used. To extend an already completed run, supply a larger
target. Other training arguments are rejected; settings come from the checkpoint.
Keep the original run folder name and data definitions. Regenerated metadata,
actual data and split indices are checked before continuing. The best-model file
is restored to the version belonging to the saved checkpoint before training resumes.

There is no mid-epoch or signal-handler save. A forced interruption can lose up
to 999 completed epochs, and no rolling checkpoint exists before the first save.
A temporary file is replaced atomically, so a failed save preserves the previous
valid checkpoint. CPU resume is tested for exact reproducibility with the same
thread count; switching device, thread count or software versions can change
numerical results. CUDA resume state handling is included but was not GPU-tested.
Legacy weights-only `.pt`
files can still be sampled but do not contain enough state for this resume command.

## Forward mean verification (no training)

Verify the conditional mean of one fixed sample, `data[0]`, using the existing
VPSDE with `beta_min=0.01`, `beta_max=20`, and `T=1`:

```bash
python -m utils.verify_forward_mean
python -m utils.verify_forward_mean --experiment 4 --samples 200 --signal-length 128 --repetitions 5000
python -m utils.verify_forward_mean --experiment 0 --samples 500 --repetitions 1000
```

Run these commands from the repository root so the script can import `src`.
Direct execution also works: `python utils/verify_forward_mean.py --experiment 3 --samples 1000 --repetitions 1000`.

`--experiment` selects 0: parabola, 1: double parabola, 2: square boundary,
3: sine (default), 4: triangular, 5: square, or 6: mixed waveforms.
`--samples` controls dataset size (default 1000; per waveform type for mixed data).
`--signal-length` controls waveform length (default 64; ignored for 2D data).
`--repetitions` controls independent diffusion realizations of the **same** sample
(default 1000), independently of dataset size. `--noisy` adds data noise;
`--seed` sets the random seed (default 42). Execution uses the CPU.

Each run saves `conditional_mean.png` (three curves at t=0.5) and
`mean_convergence.png` (101 times from 0 to 1) under
`results/forward_mean_ex_<id>_<timestamp>/`. Signal strength is the normalized
projection `dot(empirical_mean, x0) / dot(x0, x0)`, rather than a spatial average.
The theoretical coefficients are approximately 0.285968 at t=0.5 and 0.006721
at t=1. Finite-sample estimates fluctuate around the theoretical curve and can
cross zero; this is more visible for 2D samples. Zero-energy samples are rejected
because their normalized projection is undefined.

## Generated outputs

Generate new samples from a saved experiment without retraining:

```bash
python utils/generate_samples.py -gen "results/<experiment-folder>" --samples 12 --steps 500 --seed 123
```

`--generate` is an alias for `-gen`; `--n_samples` is an alias for `--samples`.
Defaults are 5 samples, seed 42, and the step count saved in the experiment config.
The image includes every requested sample and is saved in the same experiment
folder as `generated_samples_st{steps}_seed{seed}.png`. Reusing the same steps and
seed overwrites that image, even if the sample count changes.

- `data.png`: original dataset
- `forward_evolution.png`: eight forward diffusion times
- `training_loss.png`: raw training/validation losses, trailing 100-epoch means,
  and a zoom after the first 10% of epochs; the star marks the raw validation minimum
- `score_t_*.png`: learned score fields at four times
- `reverse_evolution.png`: reverse steps and displacement arrows
- `generated_samples.png`: final sampled points, or the first 10 generated waveforms in individual subplots
- `diffusion_model_sampling.gif`: animated reverse trajectory (red = original data, blue = samples)

## Structure

Replot an existing run without retraining (replaces its `training_loss.png`):

```bash
python utils/plot_losses.py "hpc_results/<experiment-folder>" --window 100
```

The smoothing window is capped at 10% of the history length (minimum 1).
Smoothing affects only the visualization, not saved losses or checkpoint selection.

- `main.py`: single entry point for the tutorial experiment
- `src/experiment.py`: CLI, fresh/resumed run setup, configuration and result saving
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
