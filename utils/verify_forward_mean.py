"""Verify the forward conditional mean of one fixed sample, without training."""
import argparse
import sys
from datetime import datetime
from pathlib import Path

# Direct execution adds utils/ to the import path; src lives in its parent.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data import (
    make_experiment_data,
    make_sine_wave_data,
    make_triangular_wave_data,
    make_square_wave_data,
    make_mixed_wave_data,
)
from src.sde import VPSDE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=int, choices=range(7), default=3,
                        help="0: parabola, 1: double parabola, 2: square boundary, "
                             "3: sine, 4: triangular, 5: square, 6: mixed waveforms")
    parser.add_argument("--samples", type=int, default=1000,
                        help="Dataset size (per waveform type for mixed data)")
    parser.add_argument("--signal-length", type=int, default=64,
                        help="Waveform length; ignored for 2D experiments")
    parser.add_argument("--repetitions", type=int, default=1000,
                        help="Independent diffusion realizations of data[0]")
    parser.add_argument("--noisy", action="store_true", help="Add noise to the original data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1 or args.repetitions < 1:
        parser.error("--samples and --repetitions must be positive")
    if args.experiment >= 3 and args.signal_length < 2:
        parser.error("--signal-length must be at least 2 for waveforms")

    torch.manual_seed(args.seed)
    if args.experiment < 3:
        data = make_experiment_data(args.samples, args.experiment, noisy=args.noisy)
    else:
        generators = (make_sine_wave_data, make_triangular_wave_data,
                      make_square_wave_data, make_mixed_wave_data)
        data = generators[args.experiment - 3](
            n_samples=args.samples, signal_length=args.signal_length, noisy=args.noisy,
        )
    x0 = data[0]
    energy = torch.dot(x0, x0)
    if not torch.isfinite(energy) or energy <= 0:
        parser.error("data[0] must have finite, nonzero energy for normalized projection")
    repeated = x0.repeat(args.repetitions, 1)
    sde = VPSDE(T_max=1, beta_min=0.01, beta_max=20.0)

    times = torch.linspace(0, 1, 101)
    # The conditional mean of a unit input is alpha(t); reuse the SDE formula.
    alpha = sde.cond_exp(torch.ones(len(times), 1), times).squeeze(1)
    empirical_projection = []
    for index, t in enumerate(times):
        samples, _, _ = sde.run_forward(repeated, t.repeat(args.repetitions))
        empirical_mean = samples.mean(dim=0)
        empirical_projection.append((torch.dot(empirical_mean, x0) / energy).item())
        if index == 50:
            midpoint_mean = empirical_mean
    theoretical_mean = sde.cond_exp(x0.unsqueeze(0), torch.tensor([0.5]))[0]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path("results") / f"forward_mean_ex_{args.experiment}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    ax.plot(x0, label="Original sample")
    ax.plot(midpoint_mean, label=f"Empirical mean ({args.repetitions} realizations)")
    ax.plot(theoretical_mean, "--", label="Theoretical mean")
    ax.set(xlabel="Coordinate index", ylabel="Amplitude", title="Conditional mean at t = 0.5")
    if args.experiment < 3:
        ax.set_xticks([0, 1], ["x", "y"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "conditional_mean.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(times, empirical_projection, label="Empirical mean projection")
    ax.plot(times, alpha, "--", label=r"Theoretical $\alpha(t)$")
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.set(xlabel="Diffusion time", ylabel="Normalized projection onto original sample",
           title="Forward mean decay toward zero")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "mean_convergence.png", dpi=140)
    plt.close(fig)

    print(f"Settings: {vars(args)}")
    print(f"Dataset shape: {tuple(data.shape)}; repeated sample shape: {tuple(repeated.shape)}")
    for index in (0, 50, 100):
        print(f"t={times[index]:.2f}: empirical coefficient={empirical_projection[index]:.6f}, "
              f"theoretical coefficient={alpha[index]:.6f}")
    print(f"Saved plots to {output_dir}/")


if __name__ == "__main__":
    main()
