"""Run the original 2D diffusion tutorial as ordinary Python."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.data import ManifoldDataset, make_manifold_data
from src.sde import VPSDE
from src.model import FullConnectedScoreModel
from src.train import train_diffusion_model
from src.sample import run_backwards
from src.utils import plot_score_vector_field
from src.visualize import plot_forward_evolution, plot_reverse_evolution, save_reverse_animation


def main():
    parser = argparse.ArgumentParser(description="Diffusion model tutorial")
    parser.add_argument("-e", "--epochs", type=int, default=50)
    parser.add_argument("-s", "--samples", type=int, default=10000)
    parser.add_argument("-ex", "--experiment", type=int, choices=(0, 1, 2, 3), default=0, help="0: Parabola | 1: Double Parabola | 2: Square Parabola | 3: Sinusoidal signal")                      
    parser.add_argument("-st", "--steps", type=int, default=10)
    parser.add_argument("-dd", "--datadim", type=int)
    args = parser.parse_args()
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    torch.manual_seed(42)

    data = make_manifold_data(args.samples, args.experiment)
    fig, ax = plt.subplots()
    ax.scatter(data[::max(1, len(data)//100), 0], data[::max(1, len(data)//100), 1])
    ax.set(xlim=(-2, 2), ylim=(-2, 2), xlabel="x", ylabel="y")
    fig.savefig(output_dir / "data.png")
    plt.close(fig)

    sde = VPSDE(T_max=1, beta_min=0.01, beta_max=2.0)
    plot_forward_evolution(data, sde, output_dir / "forward_evolution.png")

    loader = DataLoader(ManifoldDataset(data), batch_size=128, shuffle=True)

    model = FullConnectedScoreModel(data_dim=args.datadim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, losses = train_diffusion_model(
        model, sde, loader, optimizer, device=device,
        n_epochs=args.epochs, print_every_batches=10, train_score=False # True if you want to train the score network, False if you want to train the noise network
    )

    fig, ax = plt.subplots()
    ax.plot(losses)
    ax.set(xlabel="Training checkpoints", ylabel="Mean squared error")
    fig.savefig(output_dir / "training_loss.png")
    plt.close(fig)

    for time in (1.0, 0.5, 0.25, 0.0):
        plt.figure()
        plot_score_vector_field(model, t=time, min_x=-2, max_x=2, sde=sde, train_score=False)
        plt.savefig(output_dir / f"score_t_{time:.2f}.png")
        plt.close()

    x_start = torch.randn(next(iter(loader)).shape)
    trajectory, time_grid = run_backwards(model, sde, x_start, device=device,
                                          train_score=False, n_steps=args.steps,
                                          plot_evolution=False)
    fig, ax = plt.subplots()
    ax.scatter(trajectory[-1, :, 0], trajectory[-1, :, 1], s=10)
    ax.set(xlim=(-2, 2), ylim=(-2, 2), title="Reverse diffusion samples")
    fig.savefig(output_dir / "generated_samples.png")
    plt.close(fig)
    plot_reverse_evolution(trajectory, output_dir / "reverse_evolution.png")
    save_reverse_animation(trajectory, data, output_dir / "diffusion_model_sampling.gif")
    print(f"Finished: generated {len(trajectory[-1])} samples in {output_dir}/")


if __name__ == "__main__":
    main()
