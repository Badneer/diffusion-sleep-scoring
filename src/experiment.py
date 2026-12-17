"""CLI, run reconstruction and result bookkeeping for tutorial experiments."""
import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

from .checkpoint import (load_training_checkpoint, sde_settings, data_signature,
                         same_signature, selection_window, selection_start_epoch, best_validation)
from .synthetic_data import ManifoldDataset, make_experiment_data
from .data import create_dataloaders
from .model import FullConnectedScoreModel
from .sde import VPSDE

CFG_ENABLED = True
P_UNCOND = 0.1


@dataclass
class ExperimentRun:
    args: argparse.Namespace
    parser: argparse.ArgumentParser
    output_dir: Path
    resume_state: dict | None

    @property
    def saved_config(self):
        return self.resume_state["run_config"] if self.resume_state is not None else None


def prepare_run():
    parser = argparse.ArgumentParser(description="Diffusion model tutorial")
    parser.add_argument("-e", "--epochs", type=int, default=None,
                        help="Total target epochs (default: 50, or the saved target on resume)")
    parser.add_argument("--resume", type=Path, help="Resume a training_checkpoint.pt in its run folder")
    parser.add_argument("-s", "--samples", type=int, default=argparse.SUPPRESS)
    parser.add_argument("-n", "--noisy", action="store_true", default=argparse.SUPPRESS, help="Add noise to the data")
    parser.add_argument(
        "-ex", "--experiment", "-experiment", type=int,
        choices=(0, 1, 2, 3, 4, 5, 6, 7), default=argparse.SUPPRESS,
        help=("0: Parabola | 1: Double Parabola | 2: Square Parabola | "
              "3: Sinusoidal signal | 4: Triangular signal | "
              "5: Square signal | 6: Mixed signals | 7: SleepyRat Monochannel"),
    )
    parser.add_argument("-st", "--steps", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--channel",
        choices=("EEG1", "EEG2", "EMG"),
        default=argparse.SUPPRESS,
        help="Single Channel used for SleepyRat experiment 7",
    )
    args = parser.parse_args()
    resume_state = None
    saved_config = None
    if args.resume is not None:
        if set(vars(args)) - {"epochs", "resume"}:
            parser.error("With --resume, only --epochs may be supplied; other settings come from the checkpoint")
        try:
            resume_state = load_training_checkpoint(args.resume)
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            parser.error(f"Cannot resume: {error}")
        saved_config = resume_state["run_config"]
        if not isinstance(saved_config, dict):
            parser.error("This checkpoint has no main.py run configuration")
        for key in ("samples", "noisy", "experiment", "steps"):
            setattr(args, key, saved_config[key])
        if args.experiment == 7:
            args.channel = saved_config["channel"]
        conditioning = saved_config.get("conditioning", {
            "cfg_enabled": False, "num_classes": 0, "p_uncond": 0.1})
        if (conditioning != resume_state.get("conditioning", {
                "cfg_enabled": False, "num_classes": 0, "p_uncond": 0.1})
                or conditioning["num_classes"] != (3 if conditioning["cfg_enabled"] else 0)
                or saved_config["model"].get("num_classes", 0) != conditioning["num_classes"]):
            parser.error("Checkpoint contains incompatible conditioning settings")
        args.cfg = conditioning["cfg_enabled"]
        args.p_uncond = conditioning["p_uncond"]
        if args.epochs is None:
            args.epochs = resume_state["planned_epochs"]
        if args.epochs <= resume_state["completed_epoch"]:
            parser.error("--epochs must exceed the checkpoint's completed epoch")
        output_dir = args.resume.resolve().parent
        if output_dir.name != saved_config["run_name"]:
            parser.error("Resume inside the original run folder (keep its folder name unchanged)")
    else:
        args.cfg = CFG_ENABLED
        args.p_uncond = P_UNCOND

        if getattr(args, "experiment", None) == 7:
            if hasattr(args, "samples"):
                parser.error(
                    "--samples applies to synthetic experiments. "
                    "Experiment 7 uses the saved SleepyRat splits."
                )

        for key, default in {
            "samples": 10000,
            "noisy": False,
            "experiment": 0,
            "steps": 10,
        }.items():
            if not hasattr(args, key):
                setattr(args, key, default)

        if args.experiment == 7:
            args.samples = None
            args.channel = getattr(args, "channel", "EEG1")
        elif hasattr(args, "channel"):
            parser.error("--channel is only supported for experiment 7")

        if args.epochs is None:
            args.epochs = 50
    if not 0 <= args.p_uncond <= 1:
        parser.error("P_UNCOND (or the saved dropout probability) must be between 0 and 1")
    if args.cfg and args.experiment not in (6, 7):
        parser.error(
            "CFG_ENABLED=True (or a saved CFG run) "
            "requires --experiment 6 or 7"
        )
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if saved_config is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        if args.experiment == 7:
            run_name = (
                f"ex_7_{args.channel}"
                f"_e{args.epochs}_st{args.steps}_{timestamp}"
            )
        else:
            suffix = f"noisy_{timestamp}" if args.noisy else timestamp
            run_name = (
                f"ex_{args.experiment}_s{args.samples}"
                f"_e{args.epochs}_st{args.steps}_{suffix}"
            )

        output_dir = Path("results") / run_name
        output_dir.mkdir(parents=True, exist_ok=False)

    return ExperimentRun(args, parser, output_dir, resume_state)

def prepare_sleepyrat_data(run):
    args = run.args

    data_dir = Path(__file__).resolve().parent.parent / "data"
    normalized_dir = data_dir / "normalized_AB"

    channel_to_index = {
        "EEG1": 0,
        "EEG2": 1,
        "EMG": 2,
    }

    channel_index = channel_to_index[args.channel]

    batch_size = (
        run.saved_config["training"]["batch_size"]
        if run.saved_config is not None
        else 128
    )

    train_loader, val_loader = create_dataloaders(
        normalized_dir,
        batch_size=batch_size,
        channel_indices=(channel_index,),
    )

    manifest_path = normalized_dir / "preprocessing_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    with np.load(
        normalized_dir / "normalization_stats.npz",
        allow_pickle=False,
    ) as stats:
        channel_mean = float(stats["mean"][0, channel_index, 0])
        channel_std = float(stats["std"][0, channel_index, 0])

    dataset_metadata = {
        "category": "signal",
        "type": "sleepyrat",
        "seed": 42,
        "channel": args.channel,
        "channel_index": channel_index,
        "sampling_rate_hz": manifest["sampling_rate_hz"],
        "epoch_seconds": manifest["epoch_seconds"],
        "signal_length": manifest["samples_per_epoch"],
        "data_dim": manifest["samples_per_epoch"],
        "label_to_id": manifest["label_to_id"],
        "train_samples": len(train_loader.dataset),
        "validation_samples": len(val_loader.dataset),
        "preprocessing": manifest,
        "normalization": {
            "mean": channel_mean,
            "std": channel_std,
            "fit_data": "retained training epochs only",
        },
    }

    if run.saved_config is not None:
        if dataset_metadata != run.saved_config["dataset"]:
            run.parser.error(
                "SleepyRat dataset metadata differs from the saved run"
            )

    if run.resume_state is not None:
        for name, loader in (
            ("training", train_loader),
            ("validation", val_loader),
        ):
            current_signature = data_signature(loader)
            saved_signature = run.resume_state["data_signatures"][name]

            if not same_signature(current_signature, saved_signature):
                run.parser.error(
                    f"SleepyRat {name} data differs from the saved run"
                )

    preview_data = train_loader.dataset.epochs[:256].flatten(start_dim=1)

    return preview_data, dataset_metadata, train_loader, val_loader

def prepare_data(run):
    args, parser = run.args, run.parser
    saved_config, resume_state = run.saved_config, run.resume_state
    torch.manual_seed(saved_config["dataset"]["seed"] if saved_config else 42)

    if args.experiment == 7:
        return prepare_sleepyrat_data(run)

    generated = make_experiment_data(
        args.samples, args.experiment, args.noisy, return_metadata=True,
        return_labels=args.cfg,
    )

    if args.cfg:
        data, labels, dataset_metadata = generated
        dataset = TensorDataset(data, labels)
    else:
        data, dataset_metadata = generated
        dataset = ManifoldDataset(data)
    if saved_config and dataset_metadata != saved_config["dataset"]:
        parser.error("Regenerated dataset metadata differs from the saved run; restore the original data definitions")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    if train_size == 0 or val_size == 0:
        parser.error("The dataset must be large enough for nonempty training and validation splits")
    batch_size = saved_config["training"]["batch_size"] if saved_config else 128
    split_seed = saved_config["training"]["split_seed"] if saved_config else 42
    if train_size % batch_size == 1:
        parser.error("The training split would contain a singleton batch, which BatchNorm cannot process; choose a different --samples value")
    train_data, val_data = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(split_seed),
    )

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    if resume_state:
        for name, loader in (("training", train_loader), ("validation", val_loader)):
            if not same_signature(data_signature(loader), resume_state["data_signatures"][name]):
                parser.error(f"Regenerated {name} data or split indices differ from the saved run")
    return data, dataset_metadata, train_loader, val_loader


def prepare_sde(run):
    args, parser, saved_config = run.args, run.parser, run.saved_config
    if saved_config:
        settings = dict(saved_config["sde"])
        if settings.pop("class") != "VPSDE":
            parser.error("Only VPSDE checkpoints are supported by main.py")
        sde = VPSDE(**settings)
    elif args.experiment in (0, 1, 2):
        sde = VPSDE(T_max=1, beta_min=0.01, beta_max=2.0)
    elif args.experiment in (3, 4, 5, 6):
        sde = VPSDE(T_max=1, beta_min=0.01, beta_max=20.0)
    elif args.experiment == 7:
        sde = VPSDE(T_max=1, beta_min=0.01, beta_max=20.0)
    return sde


def prepare_model(run, data_dim, *, learning_rate, weight_decay):
    parser, saved_config = run.parser, run.saved_config
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if saved_config:
        settings = saved_config["model"]
        if settings["class"] != "FullConnectedScoreModel":
            parser.error("Unsupported saved model class")
        model = FullConnectedScoreModel(settings["data_dim"], settings["hidden_dim"], settings["n_hidden_layers"],
                                        num_classes=settings.get("num_classes", 0))
    else:
        model = FullConnectedScoreModel(data_dim=data_dim, num_classes=3 if run.args.cfg else 0)
    model = model.to(device)
    optimizer_settings = dict(saved_config["training"]["optimizer"]) if saved_config else {
        "class": "Adam", "lr": learning_rate, "weight_decay": weight_decay,
    }
    if optimizer_settings.pop("class") != "Adam":
        parser.error("Unsupported saved optimizer class")
    optimizer = torch.optim.Adam(model.parameters(), **optimizer_settings)
    return model, optimizer, device


def write_run_config(run, dataset_metadata, model, optimizer, sde, train_loader, val_loader):
    args, resume_state = run.args, run.resume_state
    output_dir, run_name = run.output_dir, run.output_dir.name
    batch_size = train_loader.batch_size
    split_seed = run.saved_config["training"]["split_seed"] if run.saved_config else 42
    train_size, val_size = len(train_loader.dataset), len(val_loader.dataset)
    rolling_checkpoint_path = output_dir / "training_checkpoint.pt"
    training_device = next(model.parameters()).device
    previous_seconds = resume_state["training_seconds"] if resume_state else 0.0
    config = {
        **{key: getattr(args, key) for key in ("epochs", "samples", "noisy", "experiment", "steps")},
        "run_name": run_name,
        "conditioning": {"cfg_enabled": args.cfg, "num_classes": model.num_classes,
                         "p_uncond": args.p_uncond},
        "dataset": dataset_metadata,
        "sde": sde_settings(sde),
        "model": {
            "class": type(model).__name__, "data_dim": model.output_layer.out_features,
            "hidden_dim": model.input_layer.out_features, "n_hidden_layers": len(model.hidden_layers),
            "num_classes": model.num_classes,
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
        "training": {
            "device": str(training_device),
            "device_name": torch.cuda.get_device_name(training_device) if training_device.type == "cuda" else "CPU",
            "total_time_seconds": previous_seconds, "split_seed": split_seed,
            "batch_size": batch_size, "optimizer": {"class": "Adam", **optimizer.defaults},
            "train_samples": train_size, "validation_samples": val_size,
            "completed_epochs": resume_state["completed_epoch"] if resume_state else 0,
            "status": "running",
            "selection_window": selection_window(resume_state),
            "selection_start_epoch": selection_start_epoch(resume_state),
            "checkpoint_every": 1 if args.experiment == 7 else 1000,
            "rolling_checkpoint": rolling_checkpoint_path.name,
            "loss_evaluation": {
                "model_mode": "eval", "timing": "end_of_epoch", "metric": "mean_squared_error",
                "target": "noise", "diffusion_sampling": "fresh_random_times_and_noise_per_pass",
            },
        },
    }
    if args.experiment == 7:
        config["channel"] = args.channel
    if args.cfg:
        config["training"]["loss_evaluation"]["conditioning"] = "true_labels_without_dropout"
    config_path = output_dir / f"config_{run_name}.json"
    with config_path.open("w") as stream:
        json.dump(config, stream, indent=4)
    if resume_state:
        print(f"Resuming epoch {resume_state['completed_epoch'] + 1} of {args.epochs} in {output_dir}")
    return config


def save_run_results(run, config, losses, val_losses, training_total_seconds):
    args, output_dir, run_name = run.args, run.output_dir, run.output_dir.name
    window = config["training"]["selection_window"]
    best_epoch, score = best_validation(
        val_losses, window, config["training"].get("selection_start_epoch", 1))
    best_val_loss = val_losses[best_epoch - 1]
    print(f"Selected epoch {best_epoch}: {min(window, best_epoch)}-epoch mean validation "
          f"MSE = {score:.6f}, raw MSE = {best_val_loss:.6f}")
    config["training"].update(status="complete", completed_epochs=args.epochs,
                              total_time_seconds=training_total_seconds,
                              best_epoch=best_epoch, best_validation_loss=best_val_loss,
                              best_validation_mean=score)
    np.save(output_dir / f"losses_{run_name}.npy", losses)
    np.save(output_dir / f"validation_losses_{run_name}.npy", val_losses)

    with open(output_dir / f"config_{run_name}.json", "w") as f:
        json.dump(config, f, indent=4)
