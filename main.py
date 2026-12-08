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
from src.visualize import plot_losses, plot_waveform_samples


def main():
    run = prepare_run()
    args, output_dir = run.args, run.output_dir
    data, dataset_metadata, train_loader, val_loader = prepare_data(run)

    if args.experiment in (0, 1, 2):
        fig, ax = plt.subplots()
        # 2D scatter visualization
        ax.scatter(data[::max(1, len(data)//100), 0], data[::max(1, len(data)//100), 1])
        ax.set(xlim=(-2, 2), ylim=(-2, 2), xlabel="x", ylabel="y")
        fig.savefig(output_dir / "data.png")
        plt.close(fig)
    else:
        plot_waveform_samples(
            data,
            output_dir / "data.png",
            "Example waveforms",
            sampling_rate=(
                dataset_metadata["sampling_rate_hz"]
                if args.experiment == 7 else None
            ),
            y_label=(
                "Standardized amplitude (z-score)"
                if args.experiment == 7 else "Amplitude"
            ),
        )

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
        cfg_enabled=args.cfg, p_uncond=args.p_uncond,
        n_epochs=args.epochs, train_score=False, # True if you want to train the score network, False if you want to train the noise network
        checkpoint_every=1 if args.experiment == 7 else 1000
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

    generated_dir = output_dir / "generated"
    generated_dir.mkdir(exist_ok=True)

    if args.cfg:
        if args.experiment == 7:
            class_names = (
                (0, "wake"),
                (1, "nrem"),
                (2, "rem"),
            )
        else:
            class_names = (
                (0, "sine"),
                (1, "square"),
                (2, "triangle"),
            )

        sample_shape = next(iter(train_loader))[0].shape

        for label, name in class_names:
            x_start = torch.randn(sample_shape)
            reverse_noise = torch.randn((args.steps, *sample_shape))
            labels = torch.full((sample_shape[0],), label, dtype=torch.long)
            for w in (0, 1, 2, 3):
                trajectory, _ = run_backwards(
                    model, sde, x_start, device=device, train_score=False,
                    n_steps=args.steps, plot_evolution=False,
                    y=labels, w=w, reverse_noise=reverse_noise,
                )
                if args.experiment == 7:
                    samples_standardized = (
                        trajectory[-1].numpy()[:, None, :]
                    )

                    normalization = config["dataset"]["normalization"]

                    samples_microvolts = (
                        samples_standardized * normalization["std"]
                        + normalization["mean"]
                    )

                    array_path = generated_dir / (
                        f"generated_{name}_label{label}_w{w}"
                        f"_st{args.steps}.npz"
                    )

                    np.savez(
                        array_path,
                        samples_standardized=samples_standardized,
                        samples_microvolts=samples_microvolts,
                        requested_labels=labels.numpy(),
                        channel=np.asarray(args.channel),
                        sampling_rate_hz=np.asarray(
                            config["dataset"]["sampling_rate_hz"]
                        ),
                        guidance_scale=np.asarray(w),
                    )
                plot_waveform_samples(
                    trajectory[-1], generated_dir / f"generated_{name}_label{label}_w{w}.png",
                    f"CFG {name.capitalize()} (label {label}, w={w})",
                    sampling_rate=(
                        dataset_metadata["sampling_rate_hz"]
                        if args.experiment == 7 else None
                    ),
                    y_label=(
                        "Standardized amplitude (z-score)"
                        if args.experiment == 7 else "Amplitude"
                    ),
                )
        print(f"Finished CFG sampling: saved all 3 classes at w=0, 1, 2, 3 in {generated_dir}/")
        return

    if args.experiment in (0, 1, 2):
        for time in (1.0, 0.5, 0.25, 0.0):
            plt.figure()
            plot_score_vector_field(model, t=time, min_x=-2, max_x=2, sde=sde, train_score=False)
            plt.savefig(output_dir / f"score_t_{time:.2f}.png")
            plt.close()

    x_start = torch.randn(next(iter(train_loader)).shape)
    trajectory, _ = run_backwards(model, sde, x_start, device=device,
                                          train_score=False, n_steps=args.steps,
                                          plot_evolution=False)

    if args.experiment in (0, 1, 2):
        fig, ax = plt.subplots()
        ax.scatter(trajectory[-1, :, 0], trajectory[-1, :, 1], s=10)
        ax.set(xlim=(-2, 2), ylim=(-2, 2), title="Reverse diffusion samples")
        fig.savefig(generated_dir / "generated_samples.png")
        plt.close(fig)
    else:
        plot_waveform_samples(trajectory[-1], generated_dir / "generated_samples.png",
                              "Reverse diffusion samples")

    if args.experiment in (0, 1, 2):
        plot_reverse_evolution(trajectory, generated_dir / "reverse_evolution.png")
        save_reverse_animation(trajectory, data, generated_dir / "diffusion_model_sampling.gif")

    print(f"Finished: generated {len(trajectory[-1])} samples in {generated_dir}/")


if __name__ == "__main__":
    main()
