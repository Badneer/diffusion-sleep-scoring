import torch
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import SIGNAL_LENGTH
from src.data import make_sine_wave_data, make_square_wave_data, make_triangular_wave_data

def median_bandwidth(x):
    distances = torch.cdist(x, x, p=2)
    mask = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    valid_distances = distances[mask]
    sigma = valid_distances.median().item()
    return sigma

def rbf_kernel(x, y, sigma):
    """
    Computes the RBF (Radial Basis Function) kernel between two sets of vectors.

    Args:
        x (torch.Tensor): A tensor of shape (n_samples_x, n_features).
        y (torch.Tensor): A tensor of shape (n_samples_y, n_features).
        sigma (float): The bandwidth parameter for the RBF kernel.

    Returns:
        torch.Tensor: A tensor of shape (n_samples_x, n_samples_y) containing the RBF kernel values.
    """
    # Compute the squared Euclidean distance between each pair of points in x and y
    distances = torch.cdist(x, y, p=2)
    # Compute the RBF kernel
    rbf = torch.exp(-distances ** 2 / (2 * sigma ** 2))
    return rbf

def compute_mmd2(x, y, sigma):
    Kxx = rbf_kernel(x, x, sigma)
    Kyy = rbf_kernel(y, y, sigma)
    Kxy = rbf_kernel(x, y, sigma)

    mmd2 = Kxx.mean() + Kyy.mean() - 2 * Kxy.mean()
    return mmd2

# Spectral features extraction function

def spectral_features(x):
    fft = torch.fft.rfft(x, dim=1)
    power = torch.abs(fft) ** 2 / x.shape[1] ** 2
    return power

if __name__ == "__main__":
    torch.manual_seed(42)

    n = 200

    # Generate synthetic datasets
    sine_a = make_sine_wave_data(n, SIGNAL_LENGTH, noisy=False)
    sine_b = make_sine_wave_data(n, SIGNAL_LENGTH, noisy=False)
    square = make_square_wave_data(n, SIGNAL_LENGTH, noisy=False)
    triangle = make_triangular_wave_data(n, SIGNAL_LENGTH, noisy=False)

    # Compute MMD^2 between different pairs of datasets
    print("Sine vs Sine:", compute_mmd2(sine_a, sine_b, median_bandwidth(sine_a)))
    print("Sine vs Square:", compute_mmd2(sine_a, square, median_bandwidth(sine_a)))
    print("Sine vs Triangle:", compute_mmd2(sine_a, triangle, median_bandwidth(sine_a)))

    # Compute bandwidths for raw and spectral features
    raw_sigma = median_bandwidth(sine_a)

    # Compute spectral features and their bandwidth
    spectral_sine = spectral_features(sine_a)
    spectral_sigma = median_bandwidth(spectral_sine)

    print("Raw bandwidth:", raw_sigma)
    print("Spectral bandwidth:", spectral_sigma)

    # Compute MMD^2 between spectral features of different datasets
    sine_a_spectral = spectral_features(sine_a)
    sine_b_spectral = spectral_features(sine_b)
    square_spectral = spectral_features(square)
    triangle_spectral = spectral_features(triangle)

    print("Spectral Sine vs Sine:",
        compute_mmd2(sine_a_spectral, sine_b_spectral, spectral_sigma))

    print("Spectral Sine vs Square:",
        compute_mmd2(sine_a_spectral, square_spectral, spectral_sigma))

    print("Spectral Sine vs Triangle:",
        compute_mmd2(sine_a_spectral, triangle_spectral, spectral_sigma))