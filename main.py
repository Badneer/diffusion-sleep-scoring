"""Run the original 2D diffusion tutorial as ordinary Python."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from time import perf_counter
import numpy as np


from src.train import train_diffusion_model
from src.experiment import (prepare_run, prepare_data, prepare_sde, prepare_model,
                            write_run_config, save_run_results)
from src.sample import run_backwards
from src.utils import plot_score_vector_field
from src.visualize import plot_forward_evolution, plot_reverse_evolution, save_reverse_animation
from src.visualize import plot_losses


def main():
    run = prepare_run()
    args, output_dir = run.args, run.output_dir
    data, dataset_metadata, train_loader, val_loader = prepare_data(run)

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

    sde = prepare_sde(run)
    plot_forward_evolution(data, sde, output_dir / "forward_evolution.png", experiment=args.experiment)

    run_name = output_dir.name
    checkpoint_path = output_dir / f"model_{run_name}.pt"
    rolling_checkpoint_path = output_dir / "training_checkpoint.pt"

    model, optimizer, device = prepare_model(
        run, data.shape[1], learning_rate=3e-4, weight_decay=1e-5,
    )
    config = write_run_config(run, dataset_metadata, model, optimizer, sde, train_loader, val_loader)
    previous_seconds = config["training"]["total_time_seconds"]

    if device == "cuda":
        torch.cuda.synchronize()
    training_start = perf_counter()
    model, losses, val_losses = train_diffusion_model(
        model, sde, train_loader, optimizer, device=device,
        val_dataloader=val_loader, checkpoint_path=checkpoint_path,
        rolling_checkpoint_path=rolling_checkpoint_path, resume_state=run.resume_state, run_config=config,
        n_epochs=args.epochs, print_every_batches=10, train_score=False # True if you want to train the score network, False if you want to train the noise network
    )
    if device == "cuda":
        torch.cuda.synchronize()
    training_total_seconds = previous_seconds + perf_counter() - training_start
    best_epoch = int(np.argmin(val_losses)) + 1
    best_val_loss = val_losses[best_epoch - 1]
    print(f"Best validation MSE: {best_val_loss:.6f} at epoch {best_epoch}")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    save_run_results(run, config, losses, val_losses, training_total_seconds)

    plot_losses(losses, val_losses, output_dir / "training_loss.png")

    if args.experiment in (0, 1, 2):
        for time in (1.0, 0.5, 0.25, 0.0):
            plt.figure()
            plot_score_vector_field(model, t=time, min_x=-2, max_x=2, sde=sde, train_score=False)
            plt.savefig(output_dir / f"score_t_{time:.2f}.png")
            plt.close()

    x_start = torch.randn(next(iter(train_loader)).shape)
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
