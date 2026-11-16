# Diffusion Sleep Scoring

Minimal, notebook-free implementation of the original score-based diffusion tutorial for the DTU special course on diffusion models for sleep scoring.

**Current scope:** diffusion on 2D geometry and sine, square and triangle waveforms, using a variance-preserving SDE and a fully connected noise predictor. Supports unconditional generation and class-conditioned training/sampling with Classifier-Free Guidance (CFG). This is not yet an EEG sleep-stage classifier.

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
python main.py --experiment 6 --epochs 1 --samples 256 --steps 3
```

Saved figures go to `results/` (ignored by Git); 2D experiments also save a GIF.
The original architecture notes are in `docs/`. Select experiments with
`--experiment`: 0 parabola, 1 double parabola, 2 square boundary, 3 sine,
4 triangle, 5 square, or 6 mixed waveforms. CFG requires experiment 6;
set `CFG_ENABLED = False` in `src/experiment.py` to run the other experiments.

For experiment 6, `--samples` is the count **per waveform type**, with or without
labels: `--samples 3000` generates 9,000 waveforms. `SIGNAL_LENGTH` in
`src/data.py` controls waveform length for training; archived models retain
their saved input dimension.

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

## Classifier-Free Guidance

Configure new training runs using the constants in `src/experiment.py`:

```python
CFG_ENABLED = True   # False for unconditional training
P_UNCOND = 0.1       # Per-sample probability of dropping the condition
```

With CFG enabled, you must explicitly select `--experiment 6`; any other experiment raises an error.
Labels are `0=sine`, `1=square`, `2=triangle`. Training replaces independently
selected one-hot condition rows with zeros and computes one shared MSE against
the original diffusion noise. Validation uses true labels without dropout and
reports conditional validation MSE.

After CFG training, sampling saves all three classes at guidance scales
`w=0, 1, 2, 3`. Noise predictions are combined before conversion to score:

```python
eps_guided = eps_uncond + w * (eps_cond - eps_uncond)
```

`w=0` is unconditional, `w=1` uses the ordinary conditional prediction, and
`w=2` or `w=3` strengthens guidance. Comparisons across scales for a given class
reuse the same initial Gaussian samples and reverse-process noise.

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

CFG checkpoints also save `cfg_enabled`, `num_classes` and `p_uncond`, and data
fingerprints include labels. Resume restores the saved conditioning settings,
regardless of the current constants, and rejects inconsistent checkpoint settings.
Older unconditional checkpoints remain supported.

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
Defaults are 10 samples, seed 42, and the step count saved in the experiment config.
The image includes every requested sample and is saved in the experiment's
`generated/` subfolder as `generated_samples_st{steps}_seed{seed}.png`. Reusing the same steps and
seed overwrites that image, even if the sample count changes.

Generate additional sine samples from a **CFG-trained** experiment:

```bash
python utils/generate_samples.py --generate "results/<experiment-folder>" --samples 100 --label 0 --w 1 --steps 500 --seed 123
```

Use `--label 1` for square or `--label 2` for triangle. `--w` defaults to 1;
omit `--label` for unconditional sampling, including from a CFG model. Class
labels require a conditional checkpoint; an older unconditional mixed model
cannot target a particular class. The utility loads the saved architecture and
best-validation weights without retraining.

Conditional plots are named
`generated_samples_label{label}_w{w}_st{steps}_seed{seed}.png` in the experiment
folder's `generated/` subfolder, with the class and guidance scale in the title. Use the same seed,
sample count and step count to compare guidance scales with identical random
inputs; change `--seed` to generate new samples. Every requested waveform is
plotted. The utility saves a PNG and a NumPy array of waveform values with the
same filename stem in `generated/`.

- `data.png`: original dataset
- `forward_evolution.png`: eight forward diffusion times
- `training_loss.png`: raw training/validation losses, trailing 100-epoch means,
  and a zoom after the first 10% of epochs; the star marks the raw validation minimum
- `score_t_*.png`: learned score fields at four times
- `generated/reverse_evolution.png`: reverse steps and displacement arrows
- `generated/generated_samples.png`: final sampled points, or the first 10 generated waveforms in individual subplots
- `generated/generated_{class}_label{label}_w{w}.png`: CFG samples for each class and guidance scale, up to 10 waveforms per plot
- `generated/diffusion_model_sampling.gif`: animated reverse trajectory (red = original data, blue = samples)

Score fields, reverse-evolution plots and the GIF apply to 2D experiments 0-2.
CFG runs save the class/scale plots instead of `generated_samples.png`.

## Evaluation

`utils/evaluation.py` compares generated waveforms with real ones (experiments 3-6,
or any arrays shaped `(n_samples, signal_length)`):

```bash
# after training, evaluate automatically
python main.py -ex 6 -s 3000 -e 50 -st 100 --eval
# evaluate an existing run (real data regenerated from its config and checked against it)
python utils/evaluation.py "results/<experiment-folder>"
# plain arrays, e.g. future EEG; 3D arrays (n, channels, length) need --channel
python utils/evaluation.py --real real.npy --labels labels.npy --generated gen_label0_w1_seed1.npy --fs 100
```

Generated files are read from `generated/`; label, `w`, steps and seed are parsed
from names such as `generated_samples_label0_w1_st500_seed123.npy`. Each condition
is compared with real signals of the same label (all real signals when unlabeled).
Outputs go to `evaluation/`: `metrics.json`, `<condition>_spectra.png` (PSD and
autocorrelation), `<condition>_statistics.png`, and `cfg_comparison.png` when
several guidance scales exist. Terminal lines report the mean over seeds.

- **MMD² raw / spectral**: biased RBF-kernel MMD² on waveforms and on FFT power,
  with median-distance bandwidths from the real reference set of each condition,
  fixed across guidance scales and seeds. `real` is the same metric between the
  reference and disjoint real signals of the same count: values near it are good.
- **diversity**: mean pairwise distance of generated / real signals (≈1 matches the
  real spread; ≪1 suggests mode collapse; ≫1 usually means noisy samples).
- **NN**: mean distance to the nearest real reference signal, generated / real
  (≪1 may indicate copying of training data, ≫1 off-distribution samples).

Without `--fs`, frequencies are in cycles/sample and lags in samples. The reference
set is drawn from the training dataset (up to `--n-reference 1000` per condition).
No classifier is used: class proportions of unconditional samples are not estimated.

## Structure

Replot an existing run without retraining (replaces its `training_loss.png`):

```bash
python utils/plot_losses.py "hpc_results/<experiment-folder>" --window 100
```

The smoothing window is capped at 10% of the history length (minimum 1).
Smoothing affects only the visualization, not saved losses or checkpoint selection.

- `main.py`: single entry point for the tutorial experiment
- `src/experiment.py`: CLI, fresh/resumed run setup, configuration and result saving
- `src/data.py`: 2D and waveform generation, optional mixed-waveform labels, and PyTorch dataset
- `src/sde.py`: ItoSDE and VPSDE
- `src/model.py`: fully connected score/noise network with optional class conditioning
- `src/train.py`: unconditional and CFG training, validation and checkpoint saving
- `src/sample.py`: unconditional and CFG reverse-time SDE sampling
- `utils/generate_samples.py`: generate and plot samples from saved experiment weights
- `utils/evaluation.py`: MMD², PSD, autocorrelation, statistics and diversity of generated signals
- `src/visualize.py`: forward/reverse plots and animated GIF
- `src/utils.py`: original plot helpers
- `docs/`: original architecture diagrams

## Next steps (not implemented)

Explore different continuous input signals (sine, cosine, square, sawtooth, periodic and nonperiodic) before moving toward EEG. Keep data representation and generation independent from SDE/training code. Decide later whether each example represents a point, a sampled waveform, or a full time window.

## Notes

Training defaults are 10,000 samples (per waveform type for experiment 6), 50 epochs,
and batch size 128. The VPSDE settings, Adam optimizer and noise-prediction
objective are retained. With CFG disabled, the default experiment is 0 (parabola)
and data noise is off unless `--noisy` is supplied. Figures are saved rather than
displayed as notebook output. Geometry GIFs use Matplotlib and Pillow.
