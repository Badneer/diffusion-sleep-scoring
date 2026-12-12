"""Compare real/generated SleepyRat PSDs: median and 10th–90th percentiles."""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def psd_percentiles(signals, sampling_rate):
    """One-sided, full-epoch FFT PSD in input-units squared/Hz (no smoothing)."""
    signals = np.asarray(signals, dtype=np.float64)
    if signals.ndim != 2 or not len(signals) or signals.shape[1] < 2:
        raise ValueError("Expected nonempty signals with shape (epochs, time)")
    if not np.isfinite(signals).all() or sampling_rate <= 0:
        raise ValueError("Signals must be finite and sampling rate positive")
    length = signals.shape[1]
    power = np.abs(np.fft.rfft(signals, axis=-1)) ** 2 / (sampling_rate * length)
    # Double positive frequencies, except Nyquist for an even epoch length.
    power[:, 1:-1 if length % 2 == 0 else None] *= 2
    frequencies = np.fft.rfftfreq(length, d=1 / sampling_rate)
    return frequencies, np.percentile(power, [10, 50, 90], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generated", type=Path, help="Generated samples .npz file")
    parser.add_argument("--all-guidance", action="store_true",
                        help="Overlay sibling files for all guidance scales")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--normalized-dir", type=Path)
    args = parser.parse_args()

    if args.normalized_dir is None:
        folder = "normalized_AB"
        run = args.generated.parent.parent
        config = run / f"config_{run.name}.json"
        if config.exists():
            cohorts = json.loads(config.read_text())["dataset"]["preprocessing"]["cohorts"]
            if cohorts == ["A", "B", "D"]:
                folder = "normalized"
        args.normalized_dir = Path(__file__).resolve().parents[1] / "data" / folder

    with np.load(args.generated, allow_pickle=False) as data:
        generated = data["samples_microvolts"][:, 0, :]
        channel = str(data["channel"].item())
        sampling_rate = float(data["sampling_rate_hz"].item())
        labels = np.unique(data["requested_labels"])
        guidance = float(data["guidance_scale"].item())
    if len(labels) != 1 or labels[0] not in (0, 1, 2):
        parser.error("Use samples generated for one label: 0=Wake, 1=NREM, 2=REM")
    label = int(labels[0])
    generated_sets = [(guidance, generated)]
    if args.all_guidance:
        pattern = re.sub(r"_w[^_]+", "_w*", args.generated.name, count=1)
        if pattern == args.generated.name:
            parser.error("--all-guidance expects a generated filename containing _w<scale>")
        generated_sets = []
        for path in sorted(args.generated.parent.glob(pattern)):
            with np.load(path, allow_pickle=False) as data:
                if (str(data["channel"].item()) != channel
                        or float(data["sampling_rate_hz"].item()) != sampling_rate
                        or not np.array_equal(np.unique(data["requested_labels"]), labels)):
                    parser.error(f"Incompatible channel, sampling rate or label in {path}")
                generated_sets.append((float(data["guidance_scale"].item()),
                                       data["samples_microvolts"][:, 0, :]))
        generated_sets.sort(key=lambda item: item[0])
    channel_index = ("EEG1", "EEG2", "EMG").index(channel)
    manifest = json.loads((args.normalized_dir / "preprocessing_manifest.json").read_text())
    if sampling_rate != manifest["sampling_rate_hz"]:
        parser.error("Real and generated sampling rates differ")
    with np.load(args.normalized_dir / f"{args.split}.npz", allow_pickle=False) as data:
        real = data["epochs"][data["labels"] == label, channel_index, :]
    with np.load(args.normalized_dir / "normalization_stats.npz", allow_pickle=False) as stats:
        real = real * stats["std"][0, channel_index, 0] + stats["mean"][0, channel_index, 0]
    if any(real.shape[1] != samples.shape[1] for _, samples in generated_sets):
        parser.error("Real and generated epoch lengths differ")

    frequencies, real_psd = psd_percentiles(real, sampling_rate)
    summaries = [psd_percentiles(samples, sampling_rate)[1]
                 for _, samples in generated_sets]
    fig, ax = plt.subplots(figsize=(10, 6))
    positive = frequencies > 0
    curves = [(f"Real {args.split} (n={len(real)})", real_psd, "black")]
    for index, ((scale, samples), summary) in enumerate(zip(generated_sets, summaries)):
        condition = " (unconditional)" if scale == 0 else ""
        curves.append((f"Generated w={scale:g}{condition} (n={len(samples)})",
                       summary, f"C{index % 10}"))
    for name, summary, color in curves:
        low, median, high = np.maximum(summary[:, positive], np.finfo(float).tiny)
        ax.loglog(frequencies[positive], median, color=color, label=name)
        ax.fill_between(frequencies[positive], low, high, color=color, alpha=0.1)
    stage = ("Wake", "NREM", "REM")[label]
    ax.set(xlabel="Frequency (Hz)", ylabel="PSD (µV²/Hz)",
           title=f"{channel} | {stage} reference | median and 10–90%")
    ax.legend()
    fig.tight_layout()
    stem = (re.sub(r"_w[^_]+", "_all_guidance", args.generated.stem, count=1)
            if args.all_guidance else args.generated.stem)
    output = args.generated.with_name(f"{stem}_psd_{args.split}.png")
    fig.savefig(output, dpi=150)
    plt.close(fig)
    np.savez(output.with_suffix(".npz"), frequencies_hz=frequencies,
             percentiles=np.array([10, 50, 90]), real_psd=real_psd,
             generated_psd=np.stack(summaries) if args.all_guidance else summaries[0],
             guidance_scales=np.array([scale for scale, _ in generated_sets]),
             real_count=len(real),
             generated_count=np.array([len(samples) for _, samples in generated_sets]))
    print(f"Saved PSD comparison to {output}")


if __name__ == "__main__":
    main()
