import torch
from torch.utils.data import Dataset

# ===================================== Synthetic Waveform Generation =====================================
SIGNAL_LENGTH = 128

# Shared continuous frequency range, in cycles per waveform.
SIGNAL_FREQUENCY_MIN = 1.0
SIGNAL_FREQUENCY_MAX = 3.0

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


def _sample_frequency(n_samples, frequency):
    """Draw one frequency per waveform, unless a fixed value is supplied."""
    if frequency is not None:
        return frequency
    if SIGNAL_FREQUENCY_MIN == SIGNAL_FREQUENCY_MAX:
        return SIGNAL_FREQUENCY_MIN
    return torch.empty(n_samples, 1).uniform_(SIGNAL_FREQUENCY_MIN, SIGNAL_FREQUENCY_MAX)


def make_sine_wave_data(n_samples=1000, signal_length=64, sine_frequency=None, noisy=True,
                        *, return_metadata=False):
    sin_grid = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples) * 2 * torch.pi

    sin_grid = sin_grid.unsqueeze(0)
    phase = phase.unsqueeze(1)

    frequency = _sample_frequency(n_samples, sine_frequency)
    data = torch.sin(2 * torch.pi * frequency * sin_grid + phase)
    amplitude_min, amplitude_max = SINE_SIGNAL_AMPLITUDE_MIN, SINE_SIGNAL_AMPLITUDE_MAX
    return _finish_waveform(data, noisy, amplitude_min, amplitude_max, return_metadata)

def make_triangular_wave_data(n_samples=1000, signal_length=64, triangular_frequency=None, noisy=True,
                              *, return_metadata=False):
    t = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples, 1)  # Random phase in cycles.
    frequency = _sample_frequency(n_samples, triangular_frequency)
    cycles = frequency * t.unsqueeze(0) + phase
    data = 4 * torch.abs(cycles - torch.floor(cycles + 0.5)) - 1
    amplitude_min, amplitude_max = TRIANGULAR_SIGNAL_AMPLITUDE_MIN, TRIANGULAR_SIGNAL_AMPLITUDE_MAX
    return _finish_waveform(data, noisy, amplitude_min, amplitude_max, return_metadata)

def make_square_wave_data(n_samples=1000, signal_length=64, square_frequency=None, noisy=True,
                          *, return_metadata=False):
    t = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples, 1) * 2 * torch.pi
    frequency = _sample_frequency(n_samples, square_frequency)
    wave = torch.sin(2 * torch.pi * frequency * t.unsqueeze(0) + phase)
    data = torch.where(wave >= 0, 1.0, -1.0)
    amplitude_min, amplitude_max = SQUARE_SIGNAL_AMPLITUDE_MIN, SQUARE_SIGNAL_AMPLITUDE_MAX
    return _finish_waveform(data, noisy, amplitude_min, amplitude_max, return_metadata)

def make_mixed_wave_data(n_samples=1000, signal_length=64, sine_frequency=None, triangular_frequency=None, square_frequency=None, noisy=True,
                         *, return_metadata=False, return_labels=False):
    """Generate n_samples per waveform type, with or without labels.

    Labels are 0=sine, 1=square, 2=triangle. If metadata is also requested,
    return (data, labels, metadata); otherwise return (data, labels).
    """
    sin_wave, sine_amplitude = make_sine_wave_data(n_samples, signal_length, sine_frequency=sine_frequency, noisy=noisy, return_metadata=True)
    triangular_wave, triangular_amplitude = make_triangular_wave_data(n_samples, signal_length, triangular_frequency=triangular_frequency, noisy=noisy, return_metadata=True)
    square_wave, square_amplitude = make_square_wave_data(n_samples, signal_length, square_frequency=square_frequency, noisy=noisy, return_metadata=True)

    mixed_data = torch.cat([sin_wave, triangular_wave, square_wave], dim=0)
    # Shuffle the mixed data to ensure randomness
    permutation = torch.randperm(mixed_data.size(0))
    mixed_data = mixed_data[permutation]
    if return_labels:
        labels = torch.cat([torch.full((n_samples,), label, dtype=torch.long)
                            for label in (0, 2, 1)])[permutation]
    if return_metadata:
        metadata = {"sine": sine_amplitude, "triangular": triangular_amplitude,
                    "square": square_amplitude}
        return (mixed_data, labels, metadata) if return_labels else (mixed_data, metadata)
    return (mixed_data, labels) if return_labels else mixed_data

def make_experiment_data(n_samples=10000, experiment_selector=2, noisy=True,
                         *, return_metadata=False, return_labels=False):
    """Generate data, optionally returning (data, JSON-compatible metadata).

    The caller controls the random seed; metadata records the current Torch seed.
    Each waveform samples an independent frequency from the shared bounds and
    an amplitude from its family's bounds before data noise.

    return_labels=True requires mixed experiment 6. For mixed data, n_samples
    is always per waveform type, producing 3 * n_samples rows.
    Return (data, labels), or (data, labels, metadata) when both options are set.
    Labels are 0=sine, 1=square, 2=triangle.
    """
    if return_labels and experiment_selector != 6:
        raise ValueError('return_labels=True requires experiment_selector=6')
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
        data, amplitude = make_sine_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, noisy=noisy, return_metadata=True)
        amplitudes = {"sine": amplitude}
    elif experiment_selector == 4:
        data, amplitude = make_triangular_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, noisy=noisy, return_metadata=True)
        amplitudes = {"triangular": amplitude}
    elif experiment_selector == 5:
        data, amplitude = make_square_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, noisy=noisy, return_metadata=True)
        amplitudes = {"square": amplitude}
    elif experiment_selector == 6:
        mixed = make_mixed_wave_data(n_samples=n_samples, signal_length=SIGNAL_LENGTH, noisy=noisy,
                                     return_metadata=True, return_labels=return_labels)
        if return_labels:
            data, labels, amplitudes = mixed
        else:
            data, amplitudes = mixed
    else:
        raise ValueError('Invalid experiment_selector value')
    if not return_metadata:
        return (data, labels) if return_labels else data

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
             "frequency": SIGNAL_FREQUENCY_MIN if SIGNAL_FREQUENCY_MIN == SIGNAL_FREQUENCY_MAX else {
                 "distribution": "uniform", "range": [SIGNAL_FREQUENCY_MIN, SIGNAL_FREQUENCY_MAX],
                 "upper_bound_exclusive": True, "sampling_unit": "waveform",
                 "independent_of_phase_and_amplitude": True,
             },
             "frequency_unit": "cycles_per_waveform",
             "amplitude": amplitudes[signal_type], "signal_length": SIGNAL_LENGTH,
             "phase": {"distribution": "uniform", "range": [0.0, 1.0],
                       "unit": "cycles", "upper_bound_exclusive": True},
             "noise": dict(noise)}
            for signal_type in signal_types
        ]
        metadata["shuffled"] = experiment_selector == 6
        if return_labels:
            for signal, label in zip(metadata["signals"], (0, 2, 1)):
                signal["label"] = label
    return (data, labels, metadata) if return_labels else (data, metadata)