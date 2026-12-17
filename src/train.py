import torch
from pathlib import Path
from time import perf_counter
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .sde import ItoSDE
from .checkpoint import (atomic_save, data_signature, same_signature, sde_settings,
                         selection_window, selection_start_epoch, validation_mean,
                         loader_states, restore_loader_states, rng_state, restore_rng_state)

def _evaluate_loss(model, sde, dataloader, loss_function, device, train_score, cfg_enabled=False):
    """Measure either split with fixed weights and BatchNorm running statistics."""
    model.eval()
    total_loss = 0.0
    samples = 0
    with torch.no_grad():
        for batch in dataloader:
            x_inp, labels = batch if cfg_enabled else (batch, None)
            X_t, noise, score, time = sde.run_forward_random_times(x_inp)
            if cfg_enabled:
                model_pred = model(X_t.to(device), time.to(device), labels.to(device))
            else:
                model_pred = model(X_t.to(device), time.to(device))
            target = score if train_score else noise
            loss = loss_function(target.to(device), model_pred)
            total_loss += loss.item() * len(x_inp)
            samples += len(x_inp)
    return total_loss / samples


def train_diffusion_model(
        model,
        sde: ItoSDE,
        dataloader: DataLoader,
        optimizer,
        device,
        n_epochs: int,
        train_score: bool = False,
        *,
        val_dataloader: DataLoader,
        checkpoint_path,
        rolling_checkpoint_path=None,
        checkpoint_every: int = 1000,
        resume_state=None,
        run_config=None,
        cfg_enabled: bool = False,
        p_uncond: float = 0.1,
    ):
    
    conditioning = {"cfg_enabled": cfg_enabled, "num_classes": getattr(model, "num_classes", 0),
                    "p_uncond": p_uncond}
    if not 0 <= p_uncond <= 1:
        raise ValueError("p_uncond must be between 0 and 1")
    if conditioning["num_classes"] != (3 if cfg_enabled else 0):
        raise ValueError("CFG requires num_classes=3; unconditional training requires num_classes=0")
    if cfg_enabled and train_score:
        raise ValueError("CFG training requires noise prediction (train_score=False)")
    if run_config is not None and run_config.get("conditioning", {
            "cfg_enabled": False, "num_classes": 0, "p_uncond": 0.1}) != conditioning:
        raise ValueError("Run configuration has incompatible conditioning settings")
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive")
    if len(dataloader) == 0 or len(val_dataloader) == 0:
        raise ValueError("Training and validation loaders must be nonempty")
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    if rolling_checkpoint_path is None:
        rolling_checkpoint_path = Path(checkpoint_path).parent / "training_checkpoint.pt"
    if Path(rolling_checkpoint_path).resolve() == Path(checkpoint_path).resolve():
        raise ValueError("Rolling and best-model checkpoint paths must differ")
    loaders = {"training": dataloader, "validation": val_dataloader}
    signatures = {name: data_signature(loader) for name, loader in loaders.items()}
    model = model.to(device)
    loss_function = nn.MSELoss(reduction='mean')
    train_losses = []
    val_losses = []
    window = selection_window(resume_state)
    selection_start = selection_start_epoch(resume_state)
    best_val_loss = float('inf')
    best_epoch = 0
    best_model_state = None
    start_epoch = 0
    previous_seconds = 0.0
    if resume_state is not None:
        if resume_state.get("conditioning", {
                "cfg_enabled": False, "num_classes": 0, "p_uncond": 0.1}) != conditioning:
            raise ValueError("Conditioning settings differ from the saved run")
        start_epoch = resume_state["completed_epoch"]
        if n_epochs <= start_epoch:
            raise ValueError("Total target epochs must exceed the checkpoint's completed epoch")
        if resume_state["sde_settings"] != sde_settings(sde) or resume_state["train_score"] != train_score:
            raise ValueError("SDE or prediction target differs from the saved run")
        for name, signature in signatures.items():
            if not same_signature(signature, resume_state["data_signatures"][name]):
                raise ValueError(f"Regenerated {name} data or split indices differ from the saved run")
        model.load_state_dict(resume_state["model_state"])
        optimizer.load_state_dict(resume_state["optimizer_state"])
        train_losses = list(resume_state["train_losses"])
        val_losses = list(resume_state["val_losses"])
        best_val_loss = resume_state["best_val_loss"]
        best_epoch = resume_state["best_epoch"]
        best_model_state = resume_state["best_model_state"]
        if resume_state.get("selection_window", 1) != window:
            best_epoch = start_epoch
            best_val_loss = validation_mean(val_losses, start_epoch, window)
            best_model_state = {key: value.detach().cpu().clone()
                                for key, value in model.state_dict().items()}
            print(f"Switching checkpoint selection to a {window}-epoch validation mean "
                  f"from epoch {start_epoch}")
        previous_seconds = resume_state["training_seconds"]
        restore_loader_states(resume_state["loader_states"], loaders)
        # A best-model file may have advanced past the rolling checkpoint before
        # interruption. Restore the best weights belonging to this saved epoch.
        atomic_save(best_model_state, checkpoint_path)
        restore_rng_state(resume_state["rng_state"])
    training_start = perf_counter()

    for epoch in range(start_epoch, n_epochs):
        model.train()
        for batch in dataloader:
            x_inp, labels = batch if cfg_enabled else (batch, None)
            if len(x_inp) == 1:
                raise ValueError("A singleton training batch cannot be processed by BatchNorm")
            
            #Zero gradients:
            optimizer.zero_grad()
            
            #Run forward samples:
            X_t,noise,score,time = sde.run_forward_random_times(x_inp)

            #Send to device:
            X_t = X_t.to(device)
            noise = noise.to(device)
            score = score.to(device)
            time = time.to(device)
            
            #Predict score:
            if cfg_enabled:
                condition = F.one_hot(labels.to(device=device, dtype=torch.long),
                                      num_classes=model.num_classes).to(dtype=X_t.dtype)
                drop = torch.rand(len(x_inp), device=device) < p_uncond
                condition[drop] = 0
                model_pred = model(X_t, time, condition)
            else:
                model_pred = model(X_t,time)

            #Compute loss:
            if train_score:
                loss = loss_function(score,model_pred)
            else:
                loss = loss_function(noise,model_pred)

            #Optimize:
            loss.backward()
            optimizer.step()

        # Both curves evaluate the same end-of-epoch model in the same mode.
        train_losses.append(_evaluate_loss(
            model, sde, dataloader, loss_function, device, train_score, cfg_enabled,
        ))
        avg_val_loss = _evaluate_loss(
            model, sde, val_dataloader, loss_function, device, train_score, cfg_enabled,
        )
        val_losses.append(avg_val_loss)
        metric = "conditional validation MSE" if cfg_enabled else "validation MSE"
        print(f"Epoch {epoch + 1}: training MSE = {train_losses[-1]:.6f}, "
              f"{metric} = {avg_val_loss:.6f}")
        score = validation_mean(val_losses, epoch + 1, window)
        # Until the first full window, keep the latest weights provisionally.
        if epoch + 1 <= window or score < best_val_loss:
            best_val_loss = score
            best_epoch = epoch + 1
            best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            atomic_save(best_model_state, checkpoint_path)

        if (epoch + 1) % checkpoint_every == 0 or epoch + 1 == n_epochs:
            atomic_save({
                "format_version": 1,
                "selection_window": window,
                "selection_start_epoch": selection_start,
                "completed_epoch": epoch + 1, "planned_epochs": n_epochs,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "train_losses": train_losses, "val_losses": val_losses,
                "best_val_loss": best_val_loss, "best_epoch": best_epoch,
                "best_model_state": best_model_state,
                "rng_state": rng_state(), "loader_states": loader_states(loaders),
                "data_signatures": signatures, "sde_settings": sde_settings(sde),
                "train_score": train_score, "run_config": run_config,
                "conditioning": conditioning,
                "training_seconds": previous_seconds + perf_counter() - training_start,
            }, rolling_checkpoint_path)
            print(f"Saved rolling checkpoint after epoch {epoch + 1}: {rolling_checkpoint_path}")

    return model, train_losses, val_losses
