"""Compare generated signals with real signals of shape (n_samples, signal_length).

Multichannel arrays (n_samples, n_channels, signal_length) need an explicit --channel.
"""
import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import make_experiment_data

WAVEFORM_NAMES = {0: "sine", 1: "square", 2: "triangle"}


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


# ---------------------------------------------------------------- Loading signals

def as_signals(x, channel=None):
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64)
    if x.ndim == 3:
        if channel is None:
            raise ValueError("Multichannel signals need an explicit channel index")
        x = x[:, channel]
    if x.ndim != 2:
        raise ValueError(f"Expected signals shaped (n_samples, signal_length), got {tuple(x.shape)}")
    return x


def load_generated(paths, channel=None):
    """Read generated .npy files; label, w, steps and seed are parsed from the file name."""
    generated = []
    for path in sorted(Path(p) for p in paths):
        label = re.search(r"_label(\d+)", path.stem)
        w = re.search(r"_w(\d+(?:\.\d+)?)", path.stem)
        steps = re.search(r"_st(\d+)", path.stem)
        seed = re.search(r"_seed(\d+)", path.stem)
        generated.append({
            "file": path.name,
            "label": int(label.group(1)) if label else None,
            "w": float(w.group(1)) if w else None,
            "steps": int(steps.group(1)) if steps else None,
            "seed": int(seed.group(1)) if seed else None,
            "signals": as_signals(np.load(path), channel),
        })
    return generated


def load_run(run_dir):
    """Regenerate the real dataset of a main.py run and list its generated arrays."""
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / f"config_{run_dir.name}.json").read_text())
    if config["experiment"] not in (3, 4, 5, 6):
        raise ValueError("Evaluation supports waveform experiments 3-6 only")
    cfg = config.get("conditioning", {}).get("cfg_enabled", False)
    torch.manual_seed(config["dataset"]["seed"])
    output = make_experiment_data(config["samples"], config["experiment"], config["noisy"],
                                  return_metadata=True, return_labels=cfg)
    real, labels, metadata = output if cfg else (output[0], None, output[1])
    if metadata != config["dataset"]:
        raise ValueError("Regenerated dataset differs from the saved run; restore its data definitions")
    paths = sorted((run_dir / "generated").glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No generated .npy files in {run_dir / 'generated'}")
    return {"real": real, "labels": labels, "generated_paths": paths,
            "fs": config["dataset"].get("sampling_frequency"),
            "class_names": WAVEFORM_NAMES if config["experiment"] == 6 else {}}


# ---------------------------------------------------------------- Evaluation

def compare_to_reference(signals, reference, reference_spectra, raw_bandwidth, spectral_bandwidth):
    return {
        "mmd2_raw": compute_mmd2(reference, signals, raw_bandwidth),
        "mmd2_spectral": compute_mmd2(reference_spectra, spectral_features(signals), spectral_bandwidth),
        "mean_pairwise_distance": mean_pairwise_distance(signals),
        "mean_nn_distance_to_reference": mean_nearest_neighbor_distance(signals, reference),
    }


def group_name(item):
    name = f"w={item['w']:g}" if item["w"] is not None else "generated"
    return name if item["steps"] is None else f"{name}, st={item['steps']}"


def evaluate(real, generated, output_dir, labels=None, fs=None, class_names=None,
             n_reference=1000, seed=0):
    """Compare each generated set with real signals of the same condition.

    generated: list of dicts with "file", "signals" and optional "label", "w", "steps", "seed"
    (as returned by load_generated). Bandwidths come from the real reference set of each
    condition and stay fixed across guidance scales and seeds. The real-vs-real baseline uses
    real signals disjoint from the reference set, of the same size as the generated set.
    """
    real = as_signals(real)
    labels = None if labels is None else torch.as_tensor(np.asarray(labels))
    class_names = class_names or {}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    results = {
        "settings": {"sampling_frequency": fs, "max_reference_samples": n_reference, "seed": seed,
                     "mmd2": "biased estimate, RBF kernel, median-distance bandwidth of the real reference"},
        "real_class_counts": None if labels is None else {
            class_names.get(int(label), f"label{int(label)}"): int((labels == label).sum())
            for label in labels.unique()},
        "conditions": {}, "generated": [], "summary": [],
    }

    for label in dict.fromkeys(item["label"] for item in generated):
        condition = "all" if label is None else class_names.get(label, f"label{label}")
        if label is None:
            pool = real
        elif labels is None:
            raise ValueError(f"Generated files have label {label} but no real labels were given")
        else:
            pool = real[labels == label]
        if len(pool) < 4:
            raise ValueError(f"Too few real signals for condition {condition}")
        pool = pool[torch.as_tensor(rng.permutation(len(pool)))]
        n_ref = min(n_reference, len(pool) // 2)
        reference, holdout = pool[:n_ref], pool[n_ref:]
        reference_spectra = spectral_features(reference)
        raw_bandwidth = median_bandwidth(reference)
        spectral_bandwidth = median_bandwidth(reference_spectra)
        baselines, groups = {}, {}

        for item in (item for item in generated if item["label"] == label):
            signals = item["signals"]
            if signals.shape[1] != real.shape[1]:
                raise ValueError(f"{item['file']}: signal length {signals.shape[1]} != real {real.shape[1]}")
            if not torch.isfinite(signals).all():
                print(f"Skipping {item['file']}: contains NaN or Inf")
                continue
            n = min(len(signals), len(holdout))
            signals = signals[:n]
            if n not in baselines:
                baselines[n] = compare_to_reference(holdout[:n], reference, reference_spectra,
                                                    raw_bandwidth, spectral_bandwidth)
            metrics = compare_to_reference(signals, reference, reference_spectra,
                                           raw_bandwidth, spectral_bandwidth)
            results["generated"].append({
                "file": item["file"], "condition": condition, "group": group_name(item),
                "w": item["w"], "steps": item["steps"], "seed": item["seed"], "n_samples": n,
                **metrics,
                "pairwise_distance_ratio": metrics["mean_pairwise_distance"]
                                           / baselines[n]["mean_pairwise_distance"],
                "nn_distance_ratio": metrics["mean_nn_distance_to_reference"]
                                     / baselines[n]["mean_nn_distance_to_reference"],
                "statistics": summarize_statistics(signal_statistics(signals)),
            })
            groups.setdefault(group_name(item), []).append(signals)

        results["conditions"][condition] = {
            "n_real": len(pool), "n_reference": n_ref,
            "raw_bandwidth": raw_bandwidth, "spectral_bandwidth": spectral_bandwidth,
            "real_vs_real": {str(n): baseline for n, baseline in baselines.items()},
            "real_statistics": summarize_statistics(signal_statistics(reference)),
        }
        groups = {name: torch.cat(parts) for name, parts in groups.items()}
        if groups:
            plot_condition(condition, reference, groups, fs, output_dir)

    for condition, info in results["conditions"].items():
        records = [r for r in results["generated"] if r["condition"] == condition]
        for group in dict.fromkeys(r["group"] for r in records):
            rows = [r for r in records if r["group"] == group]
            baseline = info["real_vs_real"][str(rows[0]["n_samples"])]
            summary = {"condition": condition, "group": group, "w": rows[0]["w"],
                       "steps": rows[0]["steps"], "n_files": len(rows),
                       "n_samples": rows[0]["n_samples"],
                       "real_mmd2_raw": baseline["mmd2_raw"],
                       "real_mmd2_spectral": baseline["mmd2_spectral"]}
            for key in ("mmd2_raw", "mmd2_spectral", "pairwise_distance_ratio", "nn_distance_ratio"):
                values = np.array([r[key] for r in rows])
                summary[key] = float(values.mean())
                summary[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
            results["summary"].append(summary)

    if len({row["w"] for row in results["summary"] if row["w"] is not None}) > 1:
        plot_cfg(results["summary"], output_dir)
    with open(output_dir / "metrics.json", "w") as stream:
        json.dump(results, stream, indent=2)

    for row in results["summary"]:
        print(f"{row['condition']:>9s} {row['group']:<14s} "
              f"MMD2 raw {row['mmd2_raw']:.4f} (real {row['real_mmd2_raw']:.4f})  "
              f"MMD2 spectral {row['mmd2_spectral']:.4f} (real {row['real_mmd2_spectral']:.4f})  "
              f"diversity {row['pairwise_distance_ratio']:.2f}  NN {row['nn_distance_ratio']:.2f}")
    print(f"Saved evaluation to {output_dir}")
    return results


def evaluate_run(run_dir, n_reference=1000, seed=0):
    run = load_run(run_dir)
    return evaluate(run["real"], load_generated(run["generated_paths"]), Path(run_dir) / "evaluation",
                    labels=run["labels"], fs=run["fs"], class_names=run["class_names"],
                    n_reference=n_reference, seed=seed)


# ---------------------------------------------------------------- Plots

def plot_condition(condition, reference, groups, fs, output_dir):
    frequency_unit = "cycles/sample" if fs is None else "Hz"
    max_lag = reference.shape[1] // 2
    lags = np.arange(max_lag + 1) / (1.0 if fs is None else fs)
    curves = {"real": reference, **groups}

    fig, (ax_psd, ax_acf) = plt.subplots(1, 2, figsize=(11, 4))
    for name, signals in curves.items():
        style = {"color": "black", "linewidth": 2} if name == "real" else {"linewidth": 1}
        frequencies, psd = power_spectral_density(signals, fs)
        ax_psd.semilogy(frequencies, psd, label=name, **style)
        ax_acf.plot(lags, autocorrelation(signals, max_lag), label=name, **style)
    ax_psd.set(xlabel=f"Frequency ({frequency_unit})", ylabel=f"PSD (amplitude²/{frequency_unit})",
               title=f"{condition}: average PSD")
    ax_acf.set(xlabel=f"Lag ({'samples' if fs is None else 's'})", ylabel="Autocorrelation",
               title=f"{condition}: average autocorrelation")
    ax_acf.axhline(0, color="gray", linewidth=0.5)
    ax_psd.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / f"{condition}_spectra.png", dpi=120)
    plt.close(fig)

    statistics = {name: signal_statistics(signals) for name, signals in curves.items()}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, statistic in zip(axes.flat, STATISTICS):
        ax.boxplot([statistics[name][statistic].numpy() for name in curves], showfliers=False)
        ax.set_xticks(range(1, len(curves) + 1), list(curves), rotation=30, fontsize=8)
        ax.set_title(statistic)
    fig.suptitle(f"{condition}: per-signal statistics")
    fig.tight_layout()
    fig.savefig(output_dir / f"{condition}_statistics.png", dpi=120)
    plt.close(fig)


def plot_cfg(summary, output_dir):
    panels = (("mmd2_raw", "real_mmd2_raw", "MMD² raw"),
              ("mmd2_spectral", "real_mmd2_spectral", "MMD² spectral"),
              ("pairwise_distance_ratio", None, "Pairwise distance ratio (gen / real)"),
              ("nn_distance_ratio", None, "NN distance to reference ratio (gen / real)"))
    rows = [row for row in summary if row["w"] is not None]
    lines = dict.fromkeys((row["condition"], row["steps"]) for row in rows)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (key, baseline_key, title) in zip(axes, panels):
        for color, (condition, steps) in zip(colors, lines):
            line = sorted((r for r in rows if r["condition"] == condition and r["steps"] == steps),
                          key=lambda r: r["w"])
            errors = [r[f"{key}_std"] or 0 for r in line]
            label = condition if steps is None else f"{condition}, st={steps}"
            ax.errorbar([r["w"] for r in line], [r[key] for r in line], yerr=errors,
                        marker="o", capsize=3, color=color, label=label)
            if baseline_key:
                ax.axhline(line[0][baseline_key], color=color, linestyle="--", linewidth=1)
        if baseline_key is None:
            ax.axhline(1, color="gray", linestyle="--", linewidth=1)
        ax.set(xlabel="Guidance scale w", title=title)
    axes[0].legend(fontsize=8)
    fig.text(0.5, 0.01, "Dashed: real-vs-real baseline (MMD²) or equal variability (ratios). "
             "Error bars: std over seeds.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_dir / "cfg_comparison.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- Command line

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path,
                        help="main.py results folder; its real dataset is regenerated from the config")
    parser.add_argument("--real", type=Path, help="Real signals .npy (instead of a run folder)")
    parser.add_argument("--labels", type=Path, help="Real class labels .npy, one per real signal")
    parser.add_argument("--generated", type=Path, nargs="+",
                        help="Generated .npy files (default: all files in <run>/generated)")
    parser.add_argument("--fs", type=float, help="Sampling frequency in Hz")
    parser.add_argument("--channel", type=int, help="Channel index for (n, channels, length) arrays")
    parser.add_argument("-o", "--output", type=Path, help="Output folder (default: <run>/evaluation)")
    parser.add_argument("--n-reference", type=int, default=1000,
                        help="Maximum real reference signals per condition (default: 1000)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the real reference split")
    args = parser.parse_args()

    if args.run is not None:
        if args.real is not None or args.labels is not None:
            parser.error("Use either a run folder or --real/--labels, not both")
        run = load_run(args.run)
        real, labels, class_names = run["real"], run["labels"], run["class_names"]
        generated_paths = args.generated or run["generated_paths"]
        fs = args.fs if args.fs is not None else run["fs"]
        output_dir = args.output or args.run / "evaluation"
    elif args.real is not None and args.generated:
        real = as_signals(np.load(args.real), args.channel)
        labels = None if args.labels is None else np.load(args.labels)
        class_names, fs = {}, args.fs
        generated_paths = args.generated
        output_dir = args.output or args.generated[0].parent / "evaluation"
    else:
        parser.error("Give a run folder, or --real and --generated")
    evaluate(real, load_generated(generated_paths, args.channel), output_dir, labels=labels, fs=fs,
             class_names=class_names, n_reference=args.n_reference, seed=args.seed)


if __name__ == "__main__":
    main()
