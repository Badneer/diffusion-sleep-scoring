import torch
from torch.utils.data import Dataset

SIGNAL_LENGTH = 64

SINE_SIGNAL_FREQUENCY = 1
TRIANGULAR_SIGNAL_FREQUENCY = 3
SQUARE_SIGNAL_FREQUENCY = 2

SINE_SIGNAL_AMPLITUDE_MIN = 0.5
SINE_SIGNAL_AMPLITUDE_MAX = 1.5

SQUARE_SIGNAL_AMPLITUDE_MIN = 0.5
SQUARE_SIGNAL_AMPLITUDE_MAX = 1.5

TRIANGULAR_SIGNAL_AMPLITUDE_MIN = 0.5
TRIANGULAR_SIGNAL_AMPLITUDE_MAX = 1.5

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

def _finish_waveform(data, noisy, amplitude_min, amplitude_max, return_metadata):
    """Apply per-waveform amplitude before noise, and describe the actual bounds."""
    if amplitude_min == amplitude_max:
        data = data * amplitude_min
        amplitude_metadata = amplitude_min
    else:
        data = data * torch.empty(len(data), 1).uniform_(amplitude_min, amplitude_max)
        amplitude_metadata = {
            "distribution": "uniform", "range": [amplitude_min, amplitude_max],
            "upper_bound_exclusive": True, "sampling_unit": "waveform",
            "independent_of_phase": True, "applied_before_data_noise": True,
        }
    if noisy:
        data += DATA_NOISE_STD * torch.randn_like(data)
    return (data, amplitude_metadata) if return_metadata else data


def make_sine_wave_data(n_samples=1000, signal_length=64, sine_frequency=3, noisy=True,
                        *, return_metadata=False):
    sin_grid = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples) * 2 * torch.pi

    sin_grid = sin_grid.unsqueeze(0)
    phase = phase.unsqueeze(1)

    data = torch.sin(2 * torch.pi * sine_frequency * sin_grid + phase)
    amplitude_min, amplitude_max = SINE_SIGNAL_AMPLITUDE_MIN, SINE_SIGNAL_AMPLITUDE_MAX
    return _finish_waveform(data, noisy, amplitude_min, amplitude_max, return_metadata)

def make_triangular_wave_data(n_samples=1000, signal_length=64, triangular_frequency=3, noisy=True,
                              *, return_metadata=False):
    t = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples, 1)  # Random phase in cycles.
    cycles = triangular_frequency * t.unsqueeze(0) + phase
    data = 4 * torch.abs(cycles - torch.floor(cycles + 0.5)) - 1
    amplitude_min, amplitude_max = TRIANGULAR_SIGNAL_AMPLITUDE_MIN, TRIANGULAR_SIGNAL_AMPLITUDE_MAX
    return _finish_waveform(data, noisy, amplitude_min, amplitude_max, return_metadata)

def make_square_wave_data(n_samples=1000, signal_length=64, square_frequency=3, noisy=True,
                          *, return_metadata=False):
    t = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples, 1) * 2 * torch.pi
    wave = torch.sin(2 * torch.pi * square_frequency * t.unsqueeze(0) + phase)
    data = torch.where(wave >= 0, 1.0, -1.0)
    amplitude_min, amplitude_max = SQUARE_SIGNAL_AMPLITUDE_MIN, SQUARE_SIGNAL_AMPLITUDE_MAX
    return _finish_waveform(data, noisy, amplitude_min, amplitude_max, return_metadata)

def make_mixed_wave_data(n_samples=1000, signal_length=64, sine_frequency=3, triangular_frequency=3, square_frequency=3, noisy=True,
                         *, return_metadata=False):
    sin_wave, sine_amplitude = make_sine_wave_data(n_samples, signal_length, sine_frequency=sine_frequency, noisy=noisy, return_metadata=True)
    triangular_wave, triangular_amplitude = make_triangular_wave_data(n_samples, signal_length, triangular_frequency=triangular_frequency, noisy=noisy, return_metadata=True)
    square_wave, square_amplitude = make_square_wave_data(n_samples, signal_length, square_frequency=square_frequency, noisy=noisy, return_metadata=True)

    mixed_data = torch.cat([sin_wave, triangular_wave, square_wave], dim=0)
    # Shuffle the mixed data to ensure randomness
    mixed_data = mixed_data[torch.randperm(mixed_data.size(0))]
    if return_metadata:
        return mixed_data, {"sine": sine_amplitude, "triangular": triangular_amplitude,
                            "square": square_amplitude}
    return mixed_data

def make_experiment_data(n_samples=10000, experiment_selector=2, noisy=True,
                         *, return_metadata=False):
    """Generate data, optionally returning (data, JSON-compatible metadata).

    The caller controls the random seed; metadata records the current Torch seed.
    Each waveform generator defines its own amplitude bounds before data noise.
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
        data, amplitude = make_sine_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, sine_frequency=SINE_SIGNAL_FREQUENCY, noisy=noisy, return_metadata=True)
        amplitudes = {"sine": amplitude}
    elif experiment_selector == 4:
        data, amplitude = make_triangular_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, triangular_frequency=TRIANGULAR_SIGNAL_FREQUENCY, noisy=noisy, return_metadata=True)
        amplitudes = {"triangular": amplitude}
    elif experiment_selector == 5:
        data, amplitude = make_square_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, square_frequency=SQUARE_SIGNAL_FREQUENCY, noisy=noisy, return_metadata=True)
        amplitudes = {"square": amplitude}
    elif experiment_selector == 6:
        data, amplitudes = make_mixed_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, sine_frequency=SINE_SIGNAL_FREQUENCY, triangular_frequency=TRIANGULAR_SIGNAL_FREQUENCY, square_frequency=SQUARE_SIGNAL_FREQUENCY, noisy=noisy, return_metadata=True)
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
             "amplitude": amplitudes[signal_type], "signal_length": SIGNAL_LENGTH,
             "phase": {"distribution": "uniform", "range": [0.0, 1.0],
                       "unit": "cycles", "upper_bound_exclusive": True},
             "noise": dict(noise)}
            for signal_type in signal_types
        ]
        metadata["shuffled"] = experiment_selector == 6
    return data, metadata
