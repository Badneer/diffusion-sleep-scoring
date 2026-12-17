"""Plots that reproduce the tutorial's forward and reverse diffusion visuals."""
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import MultipleLocator, MaxNLocator
import torch

from .checkpoint import VALIDATION_WINDOW, best_validation


def plot_waveform_samples(
    samples,
    output_path,
    title,
    max_samples=10,
    *,
    sampling_rate=None,
    y_label="Amplitude",
):
    """Show the first waveforms individually with common amplitude axes."""
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()
    count = min(max_samples, len(samples))
    if count < 1:
        raise ValueError("At least one waveform is required")
    columns = min(2, count)
    x_values = np.arange(samples.shape[1])
    if sampling_rate is not None:
        x_values = x_values / sampling_rate
        x_label = "Time (s)"
    else:
        x_label = "Sample index"

    fig, axes = plt.subplots(math.ceil(count / columns), columns,
                             figsize=(12, 2.2 * math.ceil(count / columns)),
                             sharex=True, sharey=True, squeeze=False,
                             constrained_layout=True)
    for index, ax in enumerate(axes.flat):
        if index >= count:
            ax.axis("off")
            continue
        ax.plot(x_values, samples[index], linewidth=1)
        ax.set(title=f"Sample {index + 1}", xlabel=x_label, ylabel=y_label)
    # Shared limits are complete only after every waveform has been plotted.
    low, high = axes.flat[0].get_ylim()
    grid_step = 0.25
    if (high - low) / grid_step > 20:
        target = (high - low) / 20
        scale = 10 ** math.floor(math.log10(target))
        grid_step = next(step * scale for step in (1, 2, 2.5, 5, 10) if step * scale >= target)
    for ax in list(axes.flat)[:count]:
        if sampling_rate is not None:
            ax.xaxis.set_major_locator(MultipleLocator(0.5))
            ax.set_xlim(0, samples.shape[1] / sampling_rate)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MultipleLocator(0.5 if grid_step == 0.25 else 4 * grid_step))
        ax.yaxis.set_minor_locator(MultipleLocator(grid_step))
        ax.tick_params(axis="both", which="major", labelsize=9)
        ax.tick_params(axis="y", which="major", labelleft=True)
        ax.set_axisbelow(True)
        ax.grid(True, which="both", axis="both", linewidth=0.5, alpha=0.4)
    fig.suptitle(f"{title} ({count} samples)")
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_losses(train_losses, val_losses, output_path, window=None,
                selection_window=VALIDATION_WINDOW, selection_start_epoch=1):
    """Show raw epoch losses and their trailing means, with a late-training zoom."""
    train_losses = np.asarray(train_losses, dtype=float)
    val_losses = np.asarray(val_losses, dtype=float)
    if (train_losses.ndim != 1 or val_losses.ndim != 1
            or len(train_losses) == 0 or len(train_losses) != len(val_losses)):
        raise ValueError("Loss histories must be nonempty 1D arrays of equal length")
    if window is None:
        window = selection_window if selection_window > 1 else min(100, max(1, len(train_losses) // 10))
    if window < 1:
        raise ValueError("The smoothing window must be positive")
    window = min(window, len(train_losses))
    epochs = np.arange(1, len(train_losses) + 1)
    best_epoch, score = best_validation(val_losses, selection_window, selection_start_epoch)
    metric = f"{min(selection_window, best_epoch)}-epoch mean validation MSE"
    zoom_start = len(train_losses) // 10
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, start, title in zip(axes, (0, zoom_start),
                                ("Full training history", "After first 10% of epochs")):
        for losses, color, label in ((train_losses, "tab:blue", "Training"),
                                      (val_losses, "tab:orange", "Validation")):
            ax.plot(epochs[start:], losses[start:], color=color, alpha=0.18, linewidth=0.7)
            smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
            visible = epochs[window - 1:] >= epochs[start]
            ax.plot(epochs[window - 1:][visible], smooth[visible], color=color,
                    linewidth=1.6, label=label)
        if best_epoch > start:
            ax.scatter(best_epoch, score, color="tab:red",
                       marker="*", s=120, zorder=3, label="Selected checkpoint")
        ax.set(title=title, xlabel="Epoch", ylabel="Mean squared error")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"Selected epoch {best_epoch} | {metric} = {score:.6f}\n"
                 f"Faint: raw epoch losses | Solid: trailing {window}-epoch mean")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_forward_evolution(data, sde, output_path, n_times=8, experiment=2):
    """Show samples as noise increases, matching notebook cell 10."""
    times = torch.linspace(0, sde.T_max, n_times) ** 2
    if experiment in (3, 4, 5, 6, 7):
        original = data[:1]
    else:
        original = data[::10]
    fig, axes = plt.subplots(2, math.ceil(n_times / 2), figsize=(16, 8))
    for ax, t in zip(axes.flat, times):
        t_vec = t.repeat(len(original))
        noised, _, _ = sde.run_forward(original, t_vec)
        if experiment in (0, 1, 2):
            ax.scatter(noised[:, 0], noised[:, 1], s=4, alpha=0.5)
            ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), title=f"t = {t:.2f}")
            ax.set_aspect("equal")
        elif experiment in (3, 4, 5, 6, 7):
            ax.plot(noised[0])
            ax.set(
                xlabel="Sample index",
                ylabel="Amplitude",
                title=f"t = {t:.2f}",
            )
            ax.set_ylim(-3, 3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_reverse_evolution(trajectory, output_path):
    """Show each reverse step and its displacement vectors (notebook cell 27)."""
    n_steps = len(trajectory) - 1
    n_cols = min(4, n_steps)
    n_rows = math.ceil(n_steps / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), squeeze=False)
    for idx, ax in enumerate(axes.flat):
        if idx >= n_steps:
            ax.axis("off")
            continue
        current = trajectory[idx]
        next_state = trajectory[idx + 1]
        delta = next_state - current
        ax.scatter(next_state[:, 0], next_state[:, 1], s=9)
        ax.quiver(next_state[:, 0], next_state[:, 1], delta[:, 0], delta[:, 1],
                  angles="xy", scale_units="xy", scale=1, width=0.002)
        ax.set(xlim=(-2, 2), ylim=(-2, 2), title=f"Step {idx + 1}/{n_steps}")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def save_reverse_animation(trajectory, data, output_path):
    """Animate the reverse diffusion samples, against the actual training data."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(data[::max(1, len(data) // 300), 0],
               data[::max(1, len(data) // 300), 1],
               s=8, color="tab:red", alpha=0.22, label="Training data")
    dots = ax.scatter([], [], s=12, color="tab:blue", label="Generated samples")
    ax.set(xlim=(-2, 2), ylim=(-2, 2), xlabel="x", ylabel="y")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")

    def update(frame):
        dots.set_offsets(trajectory[frame].numpy())
        ax.set_title(f"Reverse diffusion: step {frame}/{len(trajectory) - 1}")
        return (dots,)

    animation = FuncAnimation(fig, update, frames=len(trajectory), interval=350)
    animation.save(output_path, writer=PillowWriter(fps=3))
    plt.close(fig)
