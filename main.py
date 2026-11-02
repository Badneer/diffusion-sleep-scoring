"""Run the original 2D diffusion tutorial as ordinary Python."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from datetime import datetime
from time import perf_counter
import numpy as np
import json


from src.data import ManifoldDataset, make_experiment_data
from src.sde import VPSDE
from src.model import FullConnectedScoreModel
from src.train import train_diffusion_model
from src.sample import run_backwards
from src.utils import plot_score_vector_field
from src.visualize import plot_forward_evolution, plot_reverse_evolution, save_reverse_animation
from src.visualize import plot_losses


def main():
    parser = argparse.ArgumentParser(description="Diffusion model tutorial")
    parser.add_argument("-e", "--epochs", type=int, default=50)
    parser.add_argument("-s", "--samples", type=int, default=10000)
    parser.add_argument("-n", "--noisy", action="store_true", default=False, help="Add noise to the data")
    parser.add_argument(
        "-ex", "--experiment", "-experiment", type=int,
        choices=(0, 1, 2, 3, 4, 5, 6), default=0,
        help=("0: Parabola | 1: Double Parabola | 2: Square Parabola | "
              "3: Sinusoidal signal | 4: Triangular signal | "
              "5: Square signal | 6: Mixed signals"),
    )
    parser.add_argument("-st", "--steps", type=int, default=10)
    parser.add_argument("--evaluation-seed", type=int, default=12345,
                        help="Seed for fixed training evaluation; validation uses seed + 1")
    parser.add_argument("--hidden-dim", type=int, default=256,
                        help="Width of each hidden layer (default: 256)")
    parser.add_argument("--training-seed", type=int, default=42,
                        help="Seed for model initialization, batch order and training diffusion")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                        help="Adam learning rate (default: 0.001)")
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.hidden_dim <= 0:
        parser.error("--hidden-dim must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    run_suffix = f"h{args.hidden_dim}_lr{args.learning_rate:g}_seed{args.training_seed}_{timestamp}"
    if args.noisy:
        output_dir = Path("results/") / f"ex_{args.experiment}_s{args.samples}_e{args.epochs}_st{args.steps}_noisy_{run_suffix}"
    else:
        output_dir = Path("results/") / f"ex_{args.experiment}_s{args.samples}_e{args.epochs}_st{args.steps}_{run_suffix}"
    output_dir.mkdir(exist_ok=True)
    
    torch.manual_seed(42)

    data, dataset_metadata = make_experiment_data(
        args.samples, args.experiment, args.noisy, return_metadata=True,
    )

    dataset = ManifoldDataset(data)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    if train_size == 0 or val_size == 0:
        parser.error("The dataset must be large enough for nonempty training and validation splits")
    if train_size % 128 == 1:
        parser.error("The training split would contain a singleton batch, which BatchNorm cannot process; choose a different --samples value")
    train_data, val_data = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_data, batch_size=128, shuffle=True,
        generator=torch.Generator().manual_seed(args.training_seed),
    )
    val_loader = DataLoader(val_data, batch_size=128, shuffle=False)

    fig, ax = plt.subplots()

    if args.experiment in (0, 1, 2):
        # 2D scatter visualization
        ax.scatter(data[::max(1, len(data)//100), 0], data[::max(1, len(data)//100), 1])
        ax.set(xlim=(-2, 2), ylim=(-2, 2), xlabel="x", ylabel="y")

    elif args.experiment in (3, 4, 5, 6):
        # Plot the first five waveforms
        for i in range(5):
            ax.plot(data[i])
        ax.set(
            xlabel="Sample index",
            ylabel="Amplitude",
            title="Five example waveforms"
        )

    fig.savefig(output_dir / "data.png")
    plt.close(fig)

    
    if args.experiment in (0, 1, 2):
        sde = VPSDE(T_max=1, beta_min=0.01, beta_max=2.0)
    elif args.experiment in (3, 4, 5, 6):
        sde = VPSDE(T_max=1, beta_min=0.01, beta_max=20.0)
    plot_forward_evolution(data, sde, output_dir / "forward_evolution.png", experiment=args.experiment)

    run_name = output_dir.name
    checkpoint_path = output_dir / f"model_{run_name}.pt"
    evaluation_path = output_dir / f"evaluation_{run_name}.pt"

    torch.manual_seed(args.training_seed)
    model = FullConnectedScoreModel(data_dim=data.shape[1], hidden_dim=args.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Width changes how many random numbers initialization consumes. Reset so
    # paired runs with the same seed receive identical training diffusion noise.
    torch.manual_seed(args.training_seed)
    if device == "cuda":
        torch.cuda.synchronize()
    training_start = perf_counter()
    model, losses, val_losses = train_diffusion_model(
        model, sde, train_loader, optimizer, device=device,
        val_dataloader=val_loader, checkpoint_path=checkpoint_path,
        evaluation_seed=args.evaluation_seed, evaluation_path=evaluation_path,
        n_epochs=args.epochs, print_every_batches=10, train_score=False # True if you want to train the score network, False if you want to train the noise network
    )
    if device == "cuda":
        torch.cuda.synchronize()
    training_total_seconds = perf_counter() - training_start
    best_epoch = int(np.argmin(val_losses)) + 1
    best_val_loss = val_losses[best_epoch - 1]
    print(f"Best validation MSE: {best_val_loss:.6f} at epoch {best_epoch}")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    training_device = next(model.parameters()).device
    config = {
        **vars(args),
        "dataset": dataset_metadata,
        "model": {
            "class": type(model).__name__,
            "data_dim": model.output_layer.out_features,
            "hidden_dim": model.input_layer.out_features,
            "n_hidden_layers": len(model.hidden_layers),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
        },
        "training": {
            "device": str(training_device),
            "device_name": (
                torch.cuda.get_device_name(training_device)
                if training_device.type == "cuda" else "CPU"
            ),
            "total_time_seconds": training_total_seconds,
            "split_seed": 42,
            "training_seed": args.training_seed,
            "batch_size": 128,
            "optimizer": {"class": "Adam", "lr": args.learning_rate, "weight_decay": 1e-5},
            "torch_num_threads": torch.get_num_threads(),
            "sampling_seed": 42,
            "train_samples": train_size,
            "validation_samples": val_size,
            "loss_evaluation": {
                "model_mode": "eval",
                "timing": "end_of_epoch",
                "metric": "mean_squared_error",
                "target": "noise",
                "diffusion_sampling": "fixed_random_times_and_noise_per_sample",
                "training_seed": args.evaluation_seed,
                "validation_seed": args.evaluation_seed + 1,
                "data_file": evaluation_path.name,
                "sample_order": "split_dataset_order",
            },
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
        },
    }

    

    np.save(output_dir / f"losses_{run_name}.npy", losses)
    np.save(output_dir / f"validation_losses_{run_name}.npy", val_losses)

    with open(output_dir / f"config_{run_name}.json", "w") as f:
        json.dump(config, f, indent=4)

    plot_losses(losses, val_losses, output_dir / "training_loss.png")

    if args.experiment in (0, 1, 2):
        for time in (1.0, 0.5, 0.25, 0.0):
            plt.figure()
            plot_score_vector_field(model, t=time, min_x=-2, max_x=2, sde=sde, train_score=False)
            plt.savefig(output_dir / f"score_t_{time:.2f}.png")
            plt.close()

    torch.manual_seed(42)
    x_start = torch.randn(min(128, train_size), data.shape[1])
    trajectory, time_grid = run_backwards(model, sde, x_start, device=device,
                                          train_score=False, n_steps=args.steps,
                                          plot_evolution=False)

    fig, ax = plt.subplots()
    
    if args.experiment in (0, 1, 2):
        ax.scatter(trajectory[-1, :, 0], trajectory[-1, :, 1], s=10)
        ax.set(xlim=(-2, 2), ylim=(-2, 2), title="Reverse diffusion samples")

    elif args.experiment in (3, 4, 5, 6):
        for i in range(5):
            ax.plot(trajectory[-1, i])

        ax.set_title(f"Reverse diffusion sample {i + 1}")
        ax.set_xlabel("Sample index")
        ax.set_ylabel("Amplitude")

    fig.savefig(output_dir / "generated_samples.png")
    plt.close(fig)

    if args.experiment in (0, 1, 2):
        plot_reverse_evolution(trajectory, output_dir / "reverse_evolution.png")
        save_reverse_animation(trajectory, data, output_dir / "diffusion_model_sampling.gif")
    
    print(f"Finished: generated {len(trajectory[-1])} samples in {output_dir}/")


if __name__ == "__main__":
    main()
