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

Compare widths using `--hidden-dim` (default 256) and training randomness using
`--training-seed` (default 42). Data generation and the 80/20 split retain seed
42, and evaluation retains its separate seed. With the same training seed,
different widths receive the same batch order and training diffusion draws;
model initialization is seeded separately from those draws. Sampling uses seed
42 for all runs. These explicit RNG boundaries change results relative to older
runs, even with the default width and seed. Run folders include width and seed.

Set Adam's learning rate with `--learning-rate` (default `0.001`). For the
learning-rate comparison, keep width 512, seeds 101/102/103 and all data,
evaluation, and sampling settings fixed; compare `0.0001`, `0.0003`, and `0.001`.
Folders also include the learning rate, and configs record the actual optimizer
setting. This comparison measures performance under the same epoch budget;
smaller learning rates may need longer to converge.

To repeat the complete learning-rate experiment and produce fresh reports:

```powershell
& C:/Users/banto/miniforge3/envs/DiffusionModels/python.exe -m utils.compare_learning_rates --output results/lr_comparison_repeat
```

Run from the repository root. This trains all nine models from scratch:
width 512, learning rates 0.0001/0.0003/0.001, training seeds 101/102/103,
1,000 epochs, experiment 6 with 5,000 noisy signals per family. It then evaluates
each checkpoint with sampling seeds 123/124/125, 1,000 signals and 500 steps.
Data/split seeds stay 42 and evaluation seed stays 12345. The existing comparison
is preserved. Training artifacts remain under `results/`; the selected output
folder stores a manifest, logs, `training_runs.csv`, `generated_runs.csv`,
`summary.json`, `report.md`, and per-rate/sampling-seed evaluation folders.

Choose a fresh output folder for each new experiment. To resume an interrupted
comparison, repeat the same command and arguments with `--resume`; completed
training jobs and completed evaluations are reused and rechecked. Keep the source
code unchanged when resuming. Add `--epochs 2000` to a new comparison for a longer
training budget. `--learning-rates`, `--training-seeds`, `--sampling-seeds`,
`--hidden-dim`, `--samples`, `--generated-samples`, `--steps` and
`--evaluation-seed` are configurable. Report statistics are computed from the new
measurements; no winning learning rate is hard-coded.

For the nine-run width comparison in PowerShell:

```powershell
foreach ($width in 128, 256, 512) {
    foreach ($trainingSeed in 101, 102, 103) {
        & C:/Users/banto/miniforge3/envs/DiffusionModels/python.exe main.py --experiment 6 --samples 5000 --epochs 1000 --steps 500 --noisy --hidden-dim $width --training-seed $trainingSeed --evaluation-seed 12345
        if ($LASTEXITCODE -ne 0) { throw "Run failed: width=$width seed=$trainingSeed" }
    }
}
```

Both training and validation MSE curves are measured after each epoch using the
same final weights, `model.eval()`, and `torch.no_grad()`. Each split uses the same
sample-weighted mean MSE on fixed diffusion examples prepared before training.
`--evaluation-seed` (default 12345) controls the training evaluation examples;
validation uses seed + 1. These independent CPU generators do not consume the
training RNG stream. Training optimization still draws fresh times and noise.
Each run saves `evaluation_<run-name>.pt` containing `training` and `validation`
dictionaries with CPU tensors `X_t`, `time`, `noise`, `score`, split `indices`,
and their seeds. The same cached examples are evaluated every epoch, in split
dataset order, and can be reloaded with `torch.load(..., weights_only=True)`.
They occupy CPU memory for the duration of training.
Optimization itself still runs in `model.train()`; its batch losses are not the
plotted training curve. Historical runs may use fresh evaluation noise each
epoch or record training loss during optimization; check their saved configs
before comparing curves with new runs.

## Generated-signal distribution evaluation

Evaluate the runs listed in the width-comparison CSV without retraining:

```bash
python -m utils.evaluate_generated --runs-csv results/width_comparison_20261102/runs.csv --output results/generated_quality_20261102
```

Direct execution (`python utils/evaluate_generated.py ...`) also works. Defaults:
1,000 signals per checkpoint, 500 reverse steps, common sampling seed 123, CPU
with 4 threads and batches of 128. Both the seed and batch size define the exact
sampling realization. The evaluator validates current data/SDE against archived
evaluation tensors before using held-out real signals. It requires at least
twice `--samples` validation signals for disjoint real-reference comparisons.

Outputs include raw generated arrays, real validation signals, reference positions,
distribution and random-waveform plots, per-run CSV, grouped JSON, settings, and
a Markdown report. RMS/amplitude, spectral-power and autocorrelation distances
compare distributions without category labels; lower is closer. Metrics have
different units and are not combined into a single score. Real-versus-real
resampling supplies finite-sample context, not a statistical acceptance threshold.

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
- `generated_samples.png`: final sampled points
- `diffusion_model_sampling.gif`: animated reverse trajectory (red = original data, blue = samples)

## Structure

Replot an existing run without retraining (replaces its `training_loss.png`):

```bash
python utils/plot_losses.py "hpc_results/<experiment-folder>" --window 100
```

The smoothing window is capped at 10% of the history length (minimum 1).
Smoothing affects only the visualization, not saved losses or checkpoint selection.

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
