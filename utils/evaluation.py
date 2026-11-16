"""Compare generated signals with real signals of shape (n_samples, signal_length)."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch


# ---------------------------------------------------------------- MMD² (RBF kernel)

def median_bandwidth(x):
    distances = torch.cdist(x, x, p=2)
    mask = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    valid_distances = distances[mask]
    sigma = valid_distances.median().item()
    return sigma


def rbf_kernel(x, y, sigma):
    distances = torch.cdist(x, y, p=2)
    return torch.exp(-distances ** 2 / (2 * sigma ** 2))


def compute_mmd2(x, y, sigma):
    """Biased (V-statistic) estimate of squared MMD; MMD itself would be its square root."""
    Kxx = rbf_kernel(x, x, sigma)
    Kyy = rbf_kernel(y, y, sigma)
    Kxy = rbf_kernel(x, y, sigma)
    return (Kxx.mean() + Kyy.mean() - 2 * Kxy.mean()).item()


# ---------------------------------------------------------------- Spectra

def spectral_features(x):
    """Power of each one-sided FFT bin, |X_k|² / N²."""
    fft = torch.fft.rfft(x, dim=1)
    return torch.abs(fft) ** 2 / x.shape[1] ** 2


def power_spectral_density(x, fs=None):
    """Average one-sided PSD; sum(psd) * (fs / N) equals the mean squared amplitude.

    Without fs, frequencies are in cycles per sample (fs = 1).
    """
    fs = 1.0 if fs is None else fs
    n = x.shape[1]
    psd = spectral_features(x) * n / fs
    psd[:, 1:] *= 2
    if n % 2 == 0:
        psd[:, -1] /= 2
    frequencies = torch.fft.rfftfreq(n, d=1 / fs)
    return frequencies, psd.mean(dim=0)


# ---------------------------------------------------------------- Autocorrelation

def autocorrelation(x, max_lag):
    """Average per-signal autocorrelation (mean removed, normalized to 1 at lag 0)."""
    x = x - x.mean(dim=1, keepdim=True)
    n = x.shape[1]
    spectrum = torch.fft.rfft(x, n=2 * n, dim=1)
    autocovariance = torch.fft.irfft(spectrum.abs() ** 2, n=2 * n, dim=1)[:, :max_lag + 1]
    return (autocovariance / autocovariance[:, :1].clamp_min(1e-12)).mean(dim=0)


# ---------------------------------------------------------------- Signal statistics

STATISTICS = ("mean", "std", "rms", "min", "max", "peak_to_peak")


def signal_statistics(x):
    minimum, maximum = x.min(dim=1).values, x.max(dim=1).values
    return {"mean": x.mean(dim=1), "std": x.std(dim=1), "rms": x.square().mean(dim=1).sqrt(),
            "min": minimum, "max": maximum, "peak_to_peak": maximum - minimum}


def summarize_statistics(statistics):
    return {name: {"mean": values.mean().item(), "std": values.std().item()}
            for name, values in statistics.items()}


# ---------------------------------------------------------------- Diversity

def mean_pairwise_distance(x):
    n = len(x)
    return (torch.cdist(x, x).sum() / (n * (n - 1))).item()


def mean_nearest_neighbor_distance(x, reference):
    return torch.cdist(x, reference).min(dim=1).values.mean().item()
