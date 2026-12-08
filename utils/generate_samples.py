"""Generate samples from a saved experiment without retraining."""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.model import FullConnectedScoreModel
from src.sample import run_backwards
from src.sde import VPSDE
from src.visualize import plot_waveform_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-gen", "--generate", type=Path, required=True,
                        help="Existing experiment result folder")
    parser.add_argument("-s", "--samples", "--n_samples", dest="n_samples", type=int,
                        default=10, help="Number of samples to generate and plot (default: 10)")
    parser.add_argument("-st", "--steps", type=int,
                        help="Reverse steps (default: experiment's saved steps)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--label",
        type=int,
        choices=(0, 1, 2),
        help=(
            "Experiment 6: 0=sine, 1=square, 2=triangle. "
            "Experiment 7: 0=Wake, 1=NREM, 2=REM. "
            "Omit for unconditional sampling."
        ),
    )
    parser.add_argument("--w", type=float, default=1.0,
                        help="CFG guidance scale: 0=unconditional, 1=conditional (default: 1)")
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
    num_classes = model_config.get("num_classes", 0)
    if args.label is not None and args.label >= num_classes:
        parser.error("--label requires a saved conditional model supporting that class")
    model = FullConnectedScoreModel(
        data_dim=model_config["data_dim"],
        hidden_dim=model_config["hidden_dim"],
        n_hidden_layers=model_config["n_hidden_layers"],
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(torch.load(
        folder / f"model_{folder.name}.pt", map_location=device, weights_only=True,
    ))
    model.eval()

    beta_max = 2.0 if config["experiment"] in (0, 1, 2) else 20.0
    sde = VPSDE(T_max=1, beta_min=0.01, beta_max=beta_max)
    torch.manual_seed(args.seed)
    labels = (torch.full((args.n_samples,), args.label, dtype=torch.long)
              if args.label is not None else None)
    with torch.no_grad():
        trajectory, _ = run_backwards(
            model, sde, torch.randn(args.n_samples, model_config["data_dim"]),
            device=device, train_score=False, n_steps=steps, plot_evolution=False,
            y=labels, w=args.w,
        )
    samples = trajectory[-1].numpy()

    condition_suffix = f"_label{args.label}_w{args.w:g}" if args.label is not None else ""
    generated_dir = folder / "generated"
    generated_dir.mkdir(exist_ok=True)
    output_path = generated_dir / f"generated_samples{condition_suffix}_st{steps}_seed{args.seed}.png"
    if config["experiment"] in (0, 1, 2):
        fig, ax = plt.subplots()
        ax.scatter(samples[:, 0], samples[:, 1], s=10)
        ax.set(xlim=(-2, 2), ylim=(-2, 2), title="Reverse diffusion samples")
        fig.savefig(output_path)
        plt.close(fig)
    else:
        title = "Reverse diffusion samples"

        if args.label is not None:
            if config["experiment"] == 7:
                class_names = ("Wake", "NREM", "REM")
            else:
                class_names = ("Sine", "Square", "Triangle")

            name = class_names[args.label]
            title = f"CFG {name} (label {args.label}, w={args.w:g})"

        if config["experiment"] == 7:
            title += f" | {config['channel']}"

        plot_waveform_samples(
            samples,
            output_path,
            title,
            max_samples=args.n_samples,
        )

    if config["experiment"] == 7:
        samples_standardized = samples[:, None, :]

        normalization = config["dataset"]["normalization"]

        samples_microvolts = (
            samples_standardized * normalization["std"]
            + normalization["mean"]
        )

        requested_labels = np.full(
            args.n_samples,
            args.label if args.label is not None else -1,
            dtype=np.int64,
        )

        array_path = output_path.with_suffix(".npz")

        np.savez(
            array_path,
            samples_standardized=samples_standardized,
            samples_microvolts=samples_microvolts,
            requested_labels=requested_labels,
            channel=np.asarray(config["channel"]),
            sampling_rate_hz=np.asarray(
                config["dataset"]["sampling_rate_hz"]
            ),
            guidance_scale=np.asarray(args.w),
            seed=np.asarray(args.seed),
            sampling_steps=np.asarray(steps),
        )

        print(f"Saved generated arrays to {array_path}")
        
    print(f"Saved {args.n_samples} generated samples to {output_path}")


if __name__ == "__main__":
    main()
