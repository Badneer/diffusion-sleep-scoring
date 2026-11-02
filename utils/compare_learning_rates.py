"""Train and evaluate a reproducible learning-rate comparison for experiment 6."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.model import FullConnectedScoreModel
from src.train import _evaluate_loss

METRICS = ("mean_w1", "rms_w1", "peak_to_peak_w1", "spectral_w1_sum", "acf_w1_mean")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_logged(command, log):
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed; see {log}. Fix the error and rerun with --resume.")


def summarize(training, generated):
    """Average sampling seeds within checkpoint before describing training variation."""
    summary = []
    for rate in sorted({row["learning_rate"] for row in training}):
        t = [row for row in training if row["learning_rate"] == rate]
        q = [row for row in generated if row["learning_rate"] == rate]
        seeds = sorted({row["training_seed"] for row in t})
        best = [row["best_validation"] for row in t]
        entry = dict(learning_rate=rate, best_validation_mean=float(np.mean(best)),
                     best_validation_sd=float(np.std(best, ddof=1)) if len(best)>1 else None,
                     best_epochs=[row["best_epoch"] for row in t],
                     tail_count=sum(row["tail_count"] for row in q))
        for metric in METRICS:
            groups = [[row[metric] for row in q if row["training_seed"] == seed] for seed in seeds]
            means = [np.mean(group) for group in groups]
            entry[metric] = dict(mean=float(np.mean(means)),
                                 sd_across_training_means=float(np.std(means, ddof=1)) if len(means)>1 else None,
                                 mean_sampling_sd=float(np.mean([np.std(g, ddof=1) for g in groups]))
                                 if all(len(g)>1 for g in groups) else None)
        summary.append(entry)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results") / (
        "lr_comparison_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[.0001, .0003, .001])
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--sampling-seeds", type=int, nargs="+", default=[123, 124, 125])
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=5000, help="Training data samples per waveform family")
    parser.add_argument("--generated-samples", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--evaluation-seed", type=int, default=12345)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(not np.isfinite(rate) or rate <= 0 for rate in args.learning_rates):
        parser.error("Learning rates must be finite and positive")
    for values in (args.learning_rates, args.training_seeds, args.sampling_seeds):
        if len(set(values)) != len(values):
            parser.error("Learning rates and seed lists must not contain duplicates")
    if min(args.hidden_dim, args.epochs, args.samples, args.generated_samples, args.steps) < 1:
        parser.error("Sizes, steps and epochs must be positive")
    train_size = int(.8 * args.samples * 3)
    if train_size % 128 == 1 or args.samples*3-train_size < 2*args.generated_samples:
        parser.error("Need a nonsingleton training remainder and at least 2 * --generated-samples validation signals")
    out = args.output.resolve()
    settings = {key: value for key, value in vars(args).items() if key not in ("output", "resume")}
    if args.resume:
        if not (out / "settings.json").exists() or json.loads((out / "settings.json").read_text()) != settings:
            parser.error("--resume requires an existing output with identical experiment arguments")
    else:
        if out.exists():
            parser.error("Output already exists; choose a new folder or use --resume")
        out.mkdir(parents=True)
        (out / "settings.json").write_text(json.dumps(settings, indent=2))
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    training, generated = [], []
    reference = None
    reference_dataset = None
    real_reference = None
    torch.set_num_threads(4)
    for rate in args.learning_rates:
        rate_rows = []
        for seed in args.training_seeds:
            label = f"lr{rate:g}_seed{seed}"
            if label not in manifest:
                prefix = f"ex_6_s{args.samples}_e{args.epochs}_st{args.steps}_noisy_h{args.hidden_dim}_lr{rate:g}_seed{seed}_"
                before = set((ROOT / "results").glob(prefix + "*"))
                command = [sys.executable, "-u", "main.py", "--experiment", "6", "--noisy",
                           "--samples", str(args.samples), "--epochs", str(args.epochs),
                           "--steps", str(args.steps), "--hidden-dim", str(args.hidden_dim),
                           "--learning-rate", str(rate), "--training-seed", str(seed),
                           "--evaluation-seed", str(args.evaluation_seed)]
                print(f"Training {label}; log: {logs / (label + '.log')}", flush=True)
                run_logged(command, logs / (label + ".log"))
                created = set((ROOT / "results").glob(prefix + "*")) - before
                if len(created) != 1:
                    raise RuntimeError(f"Could not uniquely identify new run for {label}")
                manifest[label] = created.pop().name
                manifest_path.write_text(json.dumps(manifest, indent=2))
            folder = ROOT / "results" / manifest[label]
            config = json.loads((folder / f"config_{folder.name}.json").read_text())
            cache = torch.load(folder / config["training"]["loss_evaluation"]["data_file"], weights_only=True)
            if reference is None:
                reference, reference_dataset = cache, config["dataset"]
            if config["dataset"] != reference_dataset:
                raise ValueError("Dataset metadata differs between runs")
            for split in ("training", "validation"):
                for key in ("indices", "X_t", "time", "noise", "score"):
                    if not torch.equal(cache[split][key], reference[split][key]):
                        raise ValueError(f"Different evaluation inputs in {label}")
            losses = np.load(folder / f"validation_losses_{folder.name}.npy")
            if len(losses) != args.epochs or not np.isfinite(losses).all():
                raise ValueError(f"Invalid loss history in {label}")
            model = FullConnectedScoreModel(config["model"]["data_dim"], args.hidden_dim,
                                            config["model"]["n_hidden_layers"])
            model.load_state_dict(torch.load(folder / f"model_{folder.name}.pt", map_location="cpu", weights_only=True))
            replay = _evaluate_loss(model, cache["validation"], torch.nn.MSELoss(), "cpu", False, 128)
            if not np.isclose(replay, losses.min(), rtol=1e-5, atol=1e-7):
                raise ValueError(f"Checkpoint does not reproduce validation loss: {label}")
            training.append(dict(run=folder.name, learning_rate=rate, training_seed=seed,
                                 best_validation=float(losses.min()), best_epoch=int(losses.argmin()+1),
                                 final_validation=float(losses[-1]), seconds=config["training"]["total_time_seconds"]))
            rate_rows.append(dict(run=folder.name))
            write_csv(out / "training_runs.csv", training)
        listing = out / f"runs_lr{rate:g}.csv"
        write_csv(listing, rate_rows)
        for sampling_seed in args.sampling_seeds:
            label = f"lr{rate:g}_sampling{sampling_seed}"
            destination = out / "quality" / label
            if not (args.resume and (destination / "report.md").exists()):
                print(f"Evaluating {label}", flush=True)
                run_logged([sys.executable, "-u", "-m", "utils.evaluate_generated",
                            "--runs-csv", str(listing), "--runs-root", str(ROOT / "results"),
                            "--output", str(destination), "--samples", str(args.generated_samples),
                            "--steps", str(args.steps), "--sampling-seed", str(sampling_seed)],
                           logs / (label + ".log"))
            real = np.load(destination / "real_validation.npy")
            positions = np.load(destination / "reference_positions.npy")
            if real_reference is None:
                real_reference = real, positions
            if not np.array_equal(real, real_reference[0]) or not np.array_equal(positions, real_reference[1]):
                raise ValueError("Real reference differs between evaluations")
            with (destination / "runs.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            if {r["run"] for r in rows} != {r["run"] for r in rate_rows}:
                raise ValueError("Evaluation run list is incomplete or mismatched")
            for row in rows:
                x = np.load(destination / row["run"] / "generated.npy")
                if x.shape != (args.generated_samples, config["model"]["data_dim"]) or not np.isfinite(x).all():
                    raise ValueError("Invalid generated array")
                generated.append(dict(run=row["run"], learning_rate=rate, training_seed=int(row["training_seed"]),
                                      sampling_seed=sampling_seed, **{k: float(row[k]) for k in METRICS},
                                      tail_count=int(round(args.generated_samples * float(row["rms_above_2x_real_p99_fraction"])))))
            write_csv(out / "generated_runs.csv", generated)
    summary = summarize(training, generated)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    total_per_rate = len(args.training_seeds)*len(args.sampling_seeds)*args.generated_samples
    lines = [f"# Learning-rate comparison, width {args.hidden_dim}", "",
             f"{args.epochs} epochs; training seeds {args.training_seeds}; sampling seeds {args.sampling_seeds}. "
             "All models were trained afresh. Dataset, split, evaluation inputs, real references and checkpoint losses were verified.", "",
             f"| Learning rate | Best validation MSE: mean +/- SD | Best epochs | RMS W1 | Peak-to-peak W1 | Spectral W1 | ACF W1 | Tails / {total_per_rate} |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for entry in summary:
        sd = f"{entry['best_validation_sd']:.6f}" if entry['best_validation_sd'] is not None else "n/a"
        cells = [f"{entry[k]['mean']:.6g}" for k in METRICS[1:]]
        lines.append(f"| {entry['learning_rate']:g} | {entry['best_validation_mean']:.6f} +/- {sd} | "
                     f"{entry['best_epochs']} | " + " | ".join(cells) + f" | {entry['tail_count']} |")
    lines.extend(["", "Lower distances are closer; metrics have different units and are not combined. "
                  "Tail threshold: RMS > twice the real-reference 99th percentile. This is a diagnostic, not a statistical test. "
                  "Sampling repetitions reuse trained checkpoints and are not independent training runs. "
                  "summary.json separates variation across training seeds and sampling seeds. "
                  "This is validation-based selection under a fixed epoch budget, not an independent test estimate "
                  "or proof of convergence. Examine best epochs near the budget boundary before choosing a final model."])
    (out / "report.md").write_text("\n".join(lines))
    print(f"Complete. Report: {out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
