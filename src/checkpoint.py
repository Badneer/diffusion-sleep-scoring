"""Atomic checkpoint files and the state needed to resume an epoch boundary."""
import hashlib
from math import fsum
import os
from pathlib import Path

import torch

VALIDATION_WINDOW = 20


def selection_window(resume_state):
    return VALIDATION_WINDOW


def selection_start_epoch(resume_state):
    """Earliest candidate whose weights are available after a criterion change."""
    if resume_state is None:
        return 1
    if resume_state.get("selection_window", 1) != VALIDATION_WINDOW:
        return resume_state["completed_epoch"]
    return resume_state.get("selection_start_epoch", 1)


def validation_mean(losses, epoch, window):
    """Trailing mean ending at a one-based epoch."""
    width = min(window, epoch)
    return fsum(losses[epoch - width:epoch]) / width


def best_validation(losses, window, start_epoch=1):
    """Select the earliest minimum over full windows, or the latest short-run epoch."""
    first = max(start_epoch, min(window, len(losses)))
    score, epoch = min((validation_mean(losses, end, window), end)
                       for end in range(first, len(losses) + 1))
    return epoch, score


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_training_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = {"completed_epoch", "planned_epochs", "model_state", "optimizer_state",
                "train_losses", "val_losses", "best_model_state", "best_val_loss",
                "best_epoch", "rng_state", "loader_states", "data_signatures",
                "sde_settings", "train_score", "run_config", "training_seconds"}
    if not isinstance(state, dict) or state.get("format_version") != 1 or not required <= state.keys():
        raise ValueError("Expected a resumable training checkpoint, not a model-weights file")
    epoch = state["completed_epoch"]
    if (not isinstance(epoch, int) or epoch < 1 or state["planned_epochs"] < epoch
            or len(state["train_losses"]) != epoch or len(state["val_losses"]) != epoch
            or state.get("selection_window", 1) < 1
            or not 1 <= state.get("selection_start_epoch", 1) <= epoch
            or (state["best_epoch"], state["best_val_loss"]) != best_validation(
                state["val_losses"], state.get("selection_window", 1),
                state.get("selection_start_epoch", 1))):
        raise ValueError("Checkpoint contains inconsistent epoch or loss history")
    return state


def data_signature(loader):
    """Hash actual samples in split order without iterating the shuffled loader."""
    dataset = loader.dataset
    digest = hashlib.sha256()
    labeled = isinstance(dataset[0], (tuple, list))
    for start in range(0, len(dataset), 1024):
        items = [dataset[i] for i in range(start, min(start+1024, len(dataset)))]
        columns = zip(*items) if labeled else (items,)
        for column in columns:
            batch = torch.stack(list(column)).cpu().contiguous()
            digest.update(batch.view(torch.uint8).numpy().tobytes())
    first = dataset[0][0] if labeled else dataset[0]
    signature = {"sha256": digest.hexdigest(), "samples": len(dataset),
            "shape": list(first.shape), "dtype": str(first.dtype),
            "indices": torch.as_tensor(getattr(dataset, "indices", range(len(dataset))), dtype=torch.int64)}
    if labeled:
        signature.update(label_shape=list(dataset[0][1].shape), label_dtype=str(dataset[0][1].dtype))
    return signature


def same_signature(first, second):
    return (all(first[key] == second[key] for key in ("sha256", "samples", "shape", "dtype"))
            and all(first.get(key) == second.get(key) for key in ("label_shape", "label_dtype"))
            and torch.equal(first["indices"], second["indices"]))


def sde_settings(sde):
    return {"class": type(sde).__name__, **vars(sde)}


def loader_states(loaders):
    return {name: {key: generator.get_state() if generator is not None else None
                   for key, generator in (
                       ("loader", loader.generator),
                       ("sampler", getattr(loader.sampler, "generator", None)))}
            for name, loader in loaders.items()}


def restore_loader_states(states, loaders):
    for name, loader in loaders.items():
        for key, generator in (("loader", loader.generator),
                               ("sampler", getattr(loader.sampler, "generator", None))):
            saved = states[name][key]
            if (saved is None) != (generator is None):
                raise ValueError(f"DataLoader generator configuration changed: {name}/{key}")
            if generator is not None:
                generator.set_state(saved.cpu())


def rng_state():
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng_state(state):
    torch.set_rng_state(state["cpu"].cpu())
    if torch.cuda.is_available():
        if state["cuda"]:
            for index, saved in enumerate(state["cuda"][:torch.cuda.device_count()]):
                torch.cuda.set_rng_state(saved.cpu(), device=index)
        else:
            torch.cuda.manual_seed_all(torch.initial_seed())
