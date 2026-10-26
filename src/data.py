import torch
from torch.utils.data import Dataset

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

def make_sine_wave_data(n_samples=1000, signal_length=64, frequency=3, noisy=True):
    sin_grid = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples) * 2 * torch.pi

    sin_grid = sin_grid.unsqueeze(0)
    phase = phase.unsqueeze(1)

    data = torch.sin(2 * torch.pi * frequency * sin_grid + phase)

    if noisy:
        data += 0.05 * torch.randn_like(data)

    return data

def make_triangular_wave_data(n_samples=1000, signal_length=64, frequency=3, noisy=True):
    t = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples, 1)  # Random phase in cycles.
    cycles = frequency * t.unsqueeze(0) + phase
    data = 4 * torch.abs(cycles - torch.floor(cycles + 0.5)) - 1
    if noisy:
        data += 0.05 * torch.randn_like(data)
    return data

def make_square_wave_data(n_samples=1000, signal_length=64, frequency=3, noisy=True):
    t = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples, 1) * 2 * torch.pi
    wave = torch.sin(2 * torch.pi * frequency * t.unsqueeze(0) + phase)
    data = torch.where(wave >= 0, 1.0, -1.0)
    if noisy:
        data += 0.05 * torch.randn_like(data)
    return data

def make_mixed_wave_data(n_samples=1000, signal_length=64, frequency=3, noisy=True):
    sin_wave = make_sine_wave_data(n_samples, signal_length, frequency, noisy=noisy)
    triangular_wave = make_triangular_wave_data(n_samples, signal_length, frequency, noisy=noisy)
    square_wave = make_square_wave_data(n_samples, signal_length, frequency, noisy=noisy)

    mixed_data = torch.cat([sin_wave, triangular_wave, square_wave], dim=0)
    # Shuffle the mixed data to ensure randomness
    mixed_data = mixed_data[torch.randperm(mixed_data.size(0))]
    return mixed_data

def make_experiment_data(n_samples=10000, experiment_selector=2, noisy=True):
    """Original tutorial datasets: parabola, two parabolas, or noisy square."""
    if experiment_selector == 0:
        x = torch.rand(n_samples)
        y = manifold_func(x)
        data = torch.stack([x, y], dim=1)
    elif experiment_selector == 1:
        u = torch.rand(n_samples)
        shift = torch.zeros(n_samples)
        shift[:n_samples // 2] = -1.5
        data = torch.stack([u + shift, manifold_func(u)], dim=1)
    elif experiment_selector == 2:
        x = 2 * torch.rand(n_samples) - 1
        y = 2 * torch.rand(n_samples) - 1
        side = torch.randint(0, 4, (n_samples,))
        noise = 0.1 * torch.randn(n_samples, 2)
        x[side == 0] = -1
        x[side == 1] = 1
        y[side == 2] = -1
        y[side == 3] = 1
        data = torch.stack([x, y], dim=1)
        if noisy:
            data += noise
    elif experiment_selector == 3:
        data = make_sine_wave_data(n_samples=n_samples, signal_length=64, frequency=3,noisy=noisy)
    elif experiment_selector == 4:
        data = make_triangular_wave_data(n_samples=n_samples, signal_length=64, frequency=3, noisy=noisy)
    elif experiment_selector == 5:
        data = make_square_wave_data(n_samples=n_samples, signal_length=64, frequency=3, noisy=noisy)
    elif experiment_selector == 6:
        data = make_mixed_wave_data(n_samples=n_samples, signal_length=64, frequency=3, noisy=noisy)
    else:
        raise ValueError('Invalid experiment_selector value')
    return data
