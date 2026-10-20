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

def make_sine_wave_data(n_samples=1000, signal_length=64, frequency=3):
    sin_grid = torch.arange(signal_length) / signal_length
    phase = torch.rand(n_samples) * 2 * torch.pi

    sin_grid = sin_grid.unsqueeze(0)
    phase = phase.unsqueeze(1)

    data = torch.sin(2 * torch.pi * frequency * sin_grid + phase)
    return data


def make_experiment_data(n_samples=10000, experiment_selector=2):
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
        data = torch.stack([x, y], dim=1) + noise
    elif experiment_selector == 3:
        data = make_sine_wave_data(n_samples=n_samples, signal_length=64, frequency=3)
    else:
        raise ValueError('Invalid experiment_selector value')
    return data