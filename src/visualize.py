"""Plots that reproduce the tutorial's forward and reverse diffusion visuals."""
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import torch


def plot_forward_evolution(data, sde, output_path, n_times=8, experiment=2):
    """Show samples as noise increases, matching notebook cell 10."""
    times = torch.linspace(0, sde.T_max, n_times) ** 2
    if experiment in (3, 4, 5, 6):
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
        elif experiment in (3, 4, 5, 6):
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
