"""Compare generated waveforms with held-out real signals, without class labels."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance
import torch

from src.data import make_experiment_data
from src.model import FullConnectedScoreModel
from src.sample import run_backwards
from src.sde import VPSDE


def signal_features(signals):
    """Power per FFT bin and biased, centered ACF; zero ACF for constant signals."""
    x = np.asarray(signals, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite signals with shape (samples, length >= 2)")
    n = x.shape[1]
    centered = x - x.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered, axis=1)) ** 2 / n**2
    power[:, 1:-1 if n % 2 == 0 else None] *= 2
    spectrum = np.fft.rfft(centered, n=2*n, axis=1)
    acf = np.fft.irfft(np.abs(spectrum)**2, n=2*n, axis=1)[:, :n//2+1]
    acf = np.divide(acf, acf[:, :1], out=np.zeros_like(acf), where=acf[:, :1] > 1e-20)
    return dict(mean=x.mean(axis=1), rms=np.sqrt((x*x).mean(axis=1)),
                peak_to_peak=np.ptp(x, axis=1), power=power, acf=acf)


def distances(reference, generated):
    """Compare marginal distributions; these scores are not paired waveform MSE."""
    result = {key + "_w1": float(wasserstein_distance(reference[key], generated[key]))
              for key in ("mean", "rms", "peak_to_peak")}
    result["spectral_w1_sum"] = float(sum(
        wasserstein_distance(a, b) for a, b in zip(reference["power"].T, generated["power"].T)))
    result["acf_w1_mean"] = float(np.mean([
        wasserstein_distance(a, b)
        for a, b in zip(reference["acf"][:, 1:].T, generated["acf"][:, 1:].T)]))
    return result


def plot_comparison(real, generated, output):
    reference, candidate = signal_features(real), signal_features(generated)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, key in zip(axes[0], ("mean", "rms", "peak_to_peak")):
        edges = np.histogram_bin_edges(np.r_[reference[key], candidate[key]], bins=35)
        ax.hist(reference[key], bins=edges, density=True, histtype="step", label="Real validation")
        ax.hist(candidate[key], bins=edges, density=True, histtype="step", label="Generated")
        ax.set_title(key)
    for features, label in ((reference, "Real validation"), (candidate, "Generated")):
        axes[1, 0].plot(features["power"].mean(axis=0), label=label)
        axes[1, 1].plot(features["acf"].mean(axis=0), label=label)
    axes[1, 0].set(xlabel="Cycles per waveform", ylabel="Mean power per bin")
    axes[1, 1].set(xlabel="Lag (samples)", ylabel="Mean normalized ACF")
    axes[1, 2].axis("off")
    axes[1, 2].text(0, .9, "Distribution distances are saved in runs.csv.\n"
                          "Mean curves alone do not establish quality.\n"
                          "No category labels or waveform pairing used.")
    for ax in axes.flat[:-1]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "distributions.png", dpi=120)
    plt.close(fig)
    rng = np.random.default_rng(321)
    indices = rng.choice(len(generated), min(12, len(generated)), replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(12, 6), sharex=True, sharey=True)
    for ax, index in zip(axes.flat, indices):
        ax.plot(generated[index], linewidth=1)
        ax.set_title(f"Generated index {index}", fontsize=9)
    for ax in list(axes.flat)[len(indices):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "random_waveforms.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-csv", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--sampling-seed", type=int, default=123)
    parser.add_argument("--reference-seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.samples, args.steps, args.batch_size, args.threads) < 1:
        parser.error("Sample count, steps, batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    rows = list(csv.DictReader(args.runs_csv.open()))
    if not rows:
        parser.error("The run list is empty")
    configs, folders = [], []
    for row in rows:
        p = args.runs_root / row["run"]
        configs.append(json.loads((p / f"config_{p.name}.json").read_text()))
        folders.append(p)
    c = configs[0]
    if c["experiment"] not in (3, 4, 5, 6):
        parser.error("This evaluator expects waveform experiments 3-6")
    torch.manual_seed(c["dataset"]["seed"])
    data, metadata = make_experiment_data(c["samples"], c["experiment"], c["noisy"], return_metadata=True)
    if metadata != c["dataset"]:
        raise ValueError("Current data generator differs from the archived dataset metadata")
    sde = VPSDE(1, .01, 20)
    evaluation = None
    for p, config in zip(folders, configs):
        if config["dataset"] != metadata or config["experiment"] != c["experiment"]:
            raise ValueError("Runs must have identical dataset definitions")
        cache = torch.load(p / config["training"]["loss_evaluation"]["data_file"], weights_only=True)
        if evaluation is None:
            evaluation = cache
        for split in ("training", "validation"):
            for key in ("indices", "X_t", "time", "noise", "score"):
                if not torch.equal(cache[split][key], evaluation[split][key]):
                    raise ValueError(f"Different evaluation data: {p.name}, {split}, {key}")
            x = data[cache[split]["indices"]]
            expected = sde.cond_exp(x, cache[split]["time"]) + sde._mult_first_dim(
                sde.cond_std(x, cache[split]["time"]), cache[split]["noise"])
            if not torch.equal(expected, cache[split]["X_t"]):
                raise ValueError("Regenerated real data/SDE does not reproduce archived evaluation inputs")
    real = data[evaluation["validation"]["indices"]].numpy()
    if len(real) < 2 * args.samples:
        parser.error("Need at least 2 * --samples validation signals for disjoint real reference sets")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.reference_seed)
    order = rng.permutation(len(real))
    reference = real[order[:args.samples]]
    pool = real[order[args.samples:]]
    np.save(args.output / "real_validation.npy", real)
    np.save(args.output / "reference_positions.npy", order[:args.samples])
    features = signal_features(reference)
    baseline = [distances(features, signal_features(pool[rng.choice(len(pool), args.samples, replace=False)]))
                for _ in range(20)]
    baseline_summary = {key: dict(median=float(np.median([v[key] for v in baseline])),
                                p05=float(np.percentile([v[key] for v in baseline], 5)),
                                p95=float(np.percentile([v[key] for v in baseline], 95)))
                        for key in baseline[0]}
    (args.output / "real_vs_real.json").write_text(json.dumps(baseline_summary, indent=2))
    results = []
    for p, config in zip(folders, configs):
        destination = args.output / p.name
        destination.mkdir(exist_ok=True)
        model = FullConnectedScoreModel(config["model"]["data_dim"], config["model"]["hidden_dim"],
                                        config["model"]["n_hidden_layers"])
        model.load_state_dict(torch.load(p / f"model_{p.name}.pt", weights_only=True, map_location="cpu"))
        model.eval()
        chunks = []
        start = perf_counter()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(args.sampling_seed)
            for offset in range(0, args.samples, args.batch_size):
                size = min(args.batch_size, args.samples-offset)
                # Reuse the existing sampler in bounded batches, without changing its algorithm.
                with contextlib.redirect_stdout(io.StringIO()):
                    trajectory, _ = run_backwards(model, sde, torch.randn(size, config["model"]["data_dim"]),
                                                  device="cpu", train_score=False, n_steps=args.steps,
                                                  plot_evolution=False)
                chunks.append(trajectory[-1].numpy().copy())
                del trajectory
        generated = np.concatenate(chunks)
        metrics = distances(features, signal_features(generated))
        generated_rms = signal_features(generated)["rms"]
        # A descriptive tail diagnostic, not a statistical acceptance threshold.
        metrics["rms_max"] = float(generated_rms.max())
        metrics["rms_above_2x_real_p99_fraction"] = float(np.mean(
            generated_rms > 2 * np.quantile(features["rms"], .99)))
        np.save(destination / "generated.npy", generated)
        plot_comparison(reference, generated, destination)
        results.append(dict(run=p.name, width=config["model"]["hidden_dim"],
                            training_seed=config["training"]["training_seed"], **metrics))
        with (args.output / "runs.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f"{p.name}: {metrics} ({perf_counter()-start:.1f}s)", flush=True)
    grouped = []
    for width in sorted({r["width"] for r in results}):
        subset = [r for r in results if r["width"] == width]
        grouped.append(dict(width=width, runs=len(subset), **{
            key: dict(mean=float(np.mean([r[key] for r in subset])),
                      std=float(np.std([r[key] for r in subset], ddof=1)) if len(subset)>1 else None)
            for key in baseline[0]}))
    (args.output / "summary.json").write_text(json.dumps(grouped, indent=2))
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(device="cpu", torch_version=torch.__version__, numpy_version=np.__version__,
                    sde=dict(T_max=1, beta_min=.01, beta_max=20),
                    source_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (Path(__file__), Path("src/sample.py"), Path("src/data.py"))})
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2))
    lines = ["# Generated-signal evaluation", "",
             f"{args.samples} generated signals per checkpoint, {args.steps} reverse steps, "
             f"sampling seed {args.sampling_seed}, CPU, batch size {args.batch_size}.", "",
             "All runs share identical archived evaluation tensors and split indices. "
             "Regenerated data and the assumed VPSDE were checked against archived X_t. "
             "A fixed random validation subset is the real reference; 20 draws from its "
             "disjoint validation complement provide real-versus-real context.", "",
             "| Width | RMS W1 | Peak-to-peak W1 | Spectral W1 sum | ACF W1 mean |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in grouped:
        keys = ("rms_w1", "peak_to_peak_w1", "spectral_w1_sum", "acf_w1_mean")
        cells = [f"{row[k]['mean']:.6g} +/- {row[k]['std']:.3g}" if row[k]['std'] is not None
                 else f"{row[k]['mean']:.6g}" for k in keys]
        lines.append(f"| {row['width']} | " + " | ".join(cells) + " |")
    lines.extend(["", "Values are means +/- sample SD across training seeds. Lower distances "
                  "mean closer marginal distributions. Metrics have different units; do not "
                  "sum them into a single score. Spectral power uses centered, one-sided FFT "
                  "power per bin (sum equals variance), in cycles per waveform. Spectral W1 "
                  "sums distribution distances across bins. ACF W1 averages distribution "
                  "distances over nonzero lags up to half the waveform length.", "",
                  "## Real-versus-real context", ""])
    for key, value in baseline_summary.items():
        lines.append(f"- {key}: median {value['median']:.6g}, "
                     f"5th-95th percentile {value['p05']:.6g}-{value['p95']:.6g}")
    lines.extend(["", "These overlapping resamples are descriptive finite-sample context, "
                  "not independent trials, confidence intervals, or pass/fail cutoffs.", "",
                  "## Tail diagnostics", "",
                  "| Width | Training seed | Maximum generated RMS | Fraction RMS > 2 x real-reference p99 |",
                  "| --- | --- | ---: | ---: |"])
    for row in results:
        lines.append(f"| {row['width']} | {row['training_seed']} | {row['rms_max']:.6g} | "
                     f"{row['rms_above_2x_real_p99_fraction']:.4f} |")
    lines.extend(["", "The tail threshold is a heuristic diagnostic. No generated signals "
                  "were clipped or excluded. Extreme tails can dominate Wasserstein scores. "
                  "Differences reflect both the checkpoint and the existing sampler; this "
                  "experiment does not isolate the cause of failures.", "",
                  "## Limits", "",
                  "One common sampling seed was used across all models. Repeat with additional "
                  "sampling seeds before treating rankings as definitive. These metrics do not "
                  "establish full joint-distribution agreement, memorization absence, or downstream "
                  "task performance. Validation is also used for model selection. Raw generated "
                  "arrays and random waveform panels are retained per run."])
    (args.output / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
