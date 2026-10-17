import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.stats import gaussian_kde


def plot_2d_kde(data, ax=None, levels=10, gridsize=100, padding=0.2):
    """Plot a 2D kernel density estimate for points shaped (N, 2)."""
    if torch.is_tensor(data):
        data = data.detach().cpu().numpy()

    data = np.asarray(data)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("data must have shape (N, 2)")

    if ax is None:
        _, ax = plt.subplots()

    kde = gaussian_kde(data.T)

    x_min, y_min = data.min(axis=0)
    x_max, y_max = data.max(axis=0)
    x_pad = padding * max(x_max - x_min, 1e-6)
    y_pad = padding * max(y_max - y_min, 1e-6)

    x_grid = np.linspace(x_min - x_pad, x_max + x_pad, gridsize)
    y_grid = np.linspace(y_min - y_pad, y_max + y_pad, gridsize)
    xx, yy = np.meshgrid(x_grid, y_grid)

    positions = np.vstack([xx.ravel(), yy.ravel()])
    density = kde(positions).reshape(xx.shape)

    contour = ax.contourf(xx, yy, density, levels=levels, cmap="viridis")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.colorbar(contour, ax=ax, label="Density")

    return ax


def plot_score_vector_field(
    model,
    t,
    min_x=-2.0,
    max_x=2.0,
    n_grid_points=20,
    sde=None,
    train_score=False,
    normalize=False,
    min_t=1e-2,
    quiver_scale=None,
    magnitude_power=1.0,
):
    if sde is None:
        raise ValueError("sde must be provided")

    model_device = next(model.parameters()).device
    if min_t <= 0:
        raise ValueError("min_t must be positive")
    t_eval = max(float(t), min_t)

    grid = torch.linspace(min_x, max_x, n_grid_points)
    xx, yy = torch.meshgrid(grid, grid, indexing="xy")

    points = torch.stack(
        [xx.flatten(), yy.flatten()],
        dim=1,
    ).to(model_device)

    times = torch.full(
        (points.shape[0],),
        t_eval,
        device=model_device,
    )

    was_training = model.training
    model.eval()

    with torch.no_grad():
        prediction = model(points, times)

        if train_score:
            score = prediction
        else:
            time_tensor = torch.tensor(
                [t_eval],
                dtype=points.dtype,
                device=model_device,
            )
            variance = sde.cond_var(points[:1], time_tensor)
            std = torch.sqrt(torch.clamp(variance, min=1e-5))
            score = -prediction / std

    if was_training:
        model.train()

    u = score[:, 0].reshape(xx.shape).cpu().numpy()
    v = score[:, 1].reshape(yy.shape).cpu().numpy()

    if normalize:
        magnitude = np.hypot(u, v)
        u = u / np.maximum(magnitude, 1e-8)
        v = v / np.maximum(magnitude, 1e-8)
    elif magnitude_power != 1.0:
        if magnitude_power <= 0:
            raise ValueError("magnitude_power must be positive")
        magnitude = np.hypot(u, v)
        reference = max(float(np.percentile(magnitude, 5)), 1e-8)
        relative_magnitude = magnitude / reference
        factor = np.maximum(
            1.0,
            relative_magnitude ** (magnitude_power - 1.0),
        )
        u = u * factor
        v = v * factor

    if quiver_scale is None:
        quiver_scale = 8 if normalize else None

    plt.quiver(
        xx.cpu().numpy(),
        yy.cpu().numpy(),
        u,
        v,
        angles="xy",
        scale_units="xy",
        scale=quiver_scale,
        width=0.003,
        pivot="mid",
    )

    plt.xlim(min_x, max_x)
    plt.ylim(min_x, max_x)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Score vector field at t={t_eval:g}")
    plt.gca().set_aspect("equal")
    return plt.gca()