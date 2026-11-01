import torch
from torch.utils.data import Dataset

SIGNAL_LENGTH = 64

SINE_SIGNAL_FREQUENCY = 1
TRIANGULAR_SIGNAL_FREQUENCY = 3
SQUARE_SIGNAL_FREQUENCY = 2

SIGNAL_AMPLITUDE = 1

DATA_NOISE_STD = 0.02
SQUARE_NOISE_STD = 0.1

DOUBLE_PARABOLA_SHIFT = -1.5

class ManifoldDataset(Dataset):
    def __init__(self, data: torch.Tensor):
        self.data = data
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data_item = self.data[idx]
        return data_item

def manifold_func(x):
    return x**2

def make_sine_wave_data(n_samples=1000, signal_length=64, sine_frequency=3, noisy=True):
    sin_grid = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples) * 2 * torch.pi

    sin_grid = sin_grid.unsqueeze(0)
    phase = phase.unsqueeze(1)

    data = torch.sin(2 * torch.pi * sine_frequency * sin_grid + phase)

    if noisy:
        data += DATA_NOISE_STD * torch.randn_like(data)

    return data

def make_triangular_wave_data(n_samples=1000, signal_length=64, triangular_frequency=3, noisy=True):
    t = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples, 1)  # Random phase in cycles.
    cycles = triangular_frequency * t.unsqueeze(0) + phase
    data = 4 * torch.abs(cycles - torch.floor(cycles + 0.5)) - 1
    if noisy:
        data += DATA_NOISE_STD * torch.randn_like(data)
    return data

def make_square_wave_data(n_samples=1000, signal_length=64, square_frequency=3, noisy=True):
    t = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples, 1) * 2 * torch.pi
    wave = torch.sin(2 * torch.pi * square_frequency * t.unsqueeze(0) + phase)
    data = torch.where(wave >= 0, 1.0, -1.0)
    if noisy:
        data += DATA_NOISE_STD * torch.randn_like(data)
    return data

def make_mixed_wave_data(n_samples=1000, signal_length=64, sine_frequency=3, triangular_frequency=3, square_frequency=3, noisy=True):
    sin_wave = make_sine_wave_data(n_samples, signal_length, sine_frequency=sine_frequency, noisy=noisy)
    triangular_wave = make_triangular_wave_data(n_samples, signal_length, triangular_frequency=triangular_frequency, noisy=noisy)
    square_wave = make_square_wave_data(n_samples, signal_length, square_frequency=square_frequency, noisy=noisy)

    mixed_data = torch.cat([sin_wave, triangular_wave, square_wave], dim=0)
    # Shuffle the mixed data to ensure randomness
    mixed_data = mixed_data[torch.randperm(mixed_data.size(0))]
    return mixed_data

def make_experiment_data(n_samples=10000, experiment_selector=2, noisy=True,
                         *, return_metadata=False):
    """Generate data, optionally returning (data, JSON-compatible metadata).

    The caller controls the random seed; metadata records the current Torch seed.
    """
    if experiment_selector == 0:
        x = torch.rand(n_samples)
        y = manifold_func(x)
        data = torch.stack([x, y], dim=1)
        # Add noise if specified
        if noisy:
            data += DATA_NOISE_STD * torch.randn_like(data)
    elif experiment_selector == 1:
        u = torch.rand(n_samples)
        shift = torch.zeros(n_samples)
        shift[:n_samples // 2] = DOUBLE_PARABOLA_SHIFT
        data = torch.stack([u + shift, manifold_func(u)], dim=1)
        if noisy:
            data += DATA_NOISE_STD * torch.randn_like(data)
    elif experiment_selector == 2:
        x = 2 * torch.rand(n_samples) - 1
        y = 2 * torch.rand(n_samples) - 1
        side = torch.randint(0, 4, (n_samples,))
        noise = SQUARE_NOISE_STD * torch.randn(n_samples, 2)
        x[side == 0] = -1
        x[side == 1] = 1
        y[side == 2] = -1
        y[side == 3] = 1
        data = torch.stack([x, y], dim=1)
        if noisy:
            data += noise
    elif experiment_selector == 3:
        data = make_sine_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, sine_frequency=SINE_SIGNAL_FREQUENCY, noisy=noisy)
    elif experiment_selector == 4:
        data = make_triangular_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, triangular_frequency=TRIANGULAR_SIGNAL_FREQUENCY, noisy=noisy)
    elif experiment_selector == 5:
        data = make_square_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, square_frequency=SQUARE_SIGNAL_FREQUENCY, noisy=noisy)
    elif experiment_selector == 6:
        data = make_mixed_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, sine_frequency=SINE_SIGNAL_FREQUENCY, triangular_frequency=TRIANGULAR_SIGNAL_FREQUENCY, square_frequency=SQUARE_SIGNAL_FREQUENCY, noisy=noisy)
    else:
        raise ValueError('Invalid experiment_selector value')
    if not return_metadata:
        return data

    names = ("parabola", "double_parabola", "square_boundary",
             "sine", "triangular", "square", "mixed_signals")
    noise_std = (SQUARE_NOISE_STD if experiment_selector == 2 else DATA_NOISE_STD) if noisy else 0.0
    noise = {"applied": bool(noisy), "distribution": "gaussian",
             "mean": 0.0, "std": noise_std}
    metadata = {
        "category": "geometry" if experiment_selector < 3 else "signal",
        "type": names[experiment_selector],
        "requested_samples": n_samples,
        "actual_samples": len(data),
        "shape": list(data.shape),
        "data_dim": data.shape[1],
        "seed": torch.initial_seed(),
        "noise": noise,
    }
    if experiment_selector in (0, 1):
        metadata.update(equation="y = u**2", sampling_distribution="uniform",
                        sampling_range=[0.0, 1.0], sampling_upper_bound_exclusive=True)
        metadata["components"] = [
            {"x_shift": 0.0, "samples": n_samples}
        ] if experiment_selector == 0 else [
            {"x_shift": DOUBLE_PARABOLA_SHIFT, "samples": n_samples // 2},
            {"x_shift": 0.0, "samples": n_samples - n_samples // 2},
        ]
        metadata["coordinate_mapping"] = "x = u + x_shift; y = u**2"
    elif experiment_selector == 2:
        metadata.update(bounds=[-1.0, 1.0], side_selection="uniform",
                        sides=["left", "right", "bottom", "top"],
                        along_side_distribution="uniform")
    else:
        signal_types = ("sine", "triangular", "square") if experiment_selector == 6 else (names[experiment_selector],)
        metadata["signals"] = [
            {"type": signal_type, "samples": n_samples,
             "frequency": SINE_SIGNAL_FREQUENCY if signal_type == "sine" else TRIANGULAR_SIGNAL_FREQUENCY if signal_type == "triangular" else SQUARE_SIGNAL_FREQUENCY if signal_type == "square" else None,
             "frequency_unit": "cycles_per_waveform",
             "amplitude": SIGNAL_AMPLITUDE, "signal_length": SIGNAL_LENGTH,
             "phase": {"distribution": "uniform", "range": [0.0, 1.0],
                       "unit": "cycles", "upper_bound_exclusive": True},
             "noise": dict(noise)}
            for signal_type in signal_types
        ]
        metadata["shuffled"] = experiment_selector == 6
    return data, metadata
