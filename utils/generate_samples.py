"""Generate samples from a saved experiment without retraining."""
import argparse
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.model import FullConnectedScoreModel
from src.sample import run_backwards
from src.sde import VPSDE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-gen", "--generate", type=Path, required=True,
                        help="Existing experiment result folder")
    parser.add_argument("-s", "--samples", "--n_samples", dest="n_samples", type=int,
                        default=5, help="Number of samples to generate and plot (default: 5)")
    parser.add_argument("-st", "--steps", type=int,
                        help="Reverse steps (default: experiment's saved steps)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.n_samples < 1:
        parser.error("--samples must be positive")
    if not args.generate.is_dir():
        parser.error("--generate must point to an existing experiment folder")

    folder = args.generate.resolve()
    config = json.loads((folder / f"config_{folder.name}.json").read_text())
    steps = config["steps"] if args.steps is None else args.steps
    if steps < 1:
        parser.error("--steps must be positive")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_config = config["model"]
    model = FullConnectedScoreModel(
        data_dim=model_config["data_dim"],
        hidden_dim=model_config["hidden_dim"],
        n_hidden_layers=model_config["n_hidden_layers"],
    ).to(device)
    model.load_state_dict(torch.load(
        folder / f"model_{folder.name}.pt", map_location=device, weights_only=True,
    ))
    model.eval()

    beta_max = 2.0 if config["experiment"] in (0, 1, 2) else 20.0
    sde = VPSDE(T_max=1, beta_min=0.01, beta_max=beta_max)
    torch.manual_seed(args.seed)
    with torch.no_grad():
        trajectory, _ = run_backwards(
            model, sde, torch.randn(args.n_samples, model_config["data_dim"]),
            device=device, train_score=False, n_steps=steps, plot_evolution=False,
        )
    samples = trajectory[-1].numpy()

    if config["experiment"] in (0, 1, 2):
        fig, ax = plt.subplots()
        ax.scatter(samples[:, 0], samples[:, 1], s=10)
        ax.set(xlabel="x", ylabel="y", aspect="equal")
    else:
        n_cols = min(4, args.n_samples)
        n_rows = math.ceil(args.n_samples / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 2.5 * n_rows),
                                 squeeze=False)
        for index, ax in enumerate(axes.flat):
            if index >= args.n_samples:
                ax.axis("off")
                continue
            ax.plot(samples[index])
            ax.set(title=f"Sample {index + 1}", xlabel="Sample index", ylabel="Amplitude")
    fig.suptitle(f"{args.n_samples} generated samples | steps={steps} | seed={args.seed}")
    fig.tight_layout()
    output_path = folder / f"generated_samples_st{steps}_seed{args.seed}.png"
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved {args.n_samples} generated samples to {output_path}")


if __name__ == "__main__":
    main()
