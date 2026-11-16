import torch
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import SIGNAL_LENGTH
from src.data import make_sine_wave_data, make_square_wave_data, make_triangular_wave_data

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

    mmd = Kxx.mean() + Kyy.mean() - 2 * Kxy.mean()
    return mmd

if __name__ == "__main__":
    torch.manual_seed(42)

    n = 200

    sine_a = make_sine_wave_data(n, SIGNAL_LENGTH, noisy=False)
    sine_b = make_sine_wave_data(n, SIGNAL_LENGTH, noisy=False)
    square = make_square_wave_data(n, SIGNAL_LENGTH, noisy=False)
    triangle = make_triangular_wave_data(n, SIGNAL_LENGTH, noisy=False)

    sigma = 5

    print("Sine vs Sine:", compute_mmd2(sine_a, sine_b, sigma))
    print("Sine vs Square:", compute_mmd2(sine_a, square, sigma))
    print("Sine vs Triangle:", compute_mmd2(sine_a, triangle, sigma))