import torch
from pathlib import Path
from time import perf_counter
from torch import nn
from torch.utils.data import DataLoader
from .sde import ItoSDE
from .checkpoint import (atomic_save, data_signature, same_signature, sde_settings,
                         loader_states, restore_loader_states, rng_state, restore_rng_state)

def _evaluate_loss(model, sde, dataloader, loss_function, device, train_score):
    """Measure either split with fixed weights and BatchNorm running statistics."""
    model.eval()
    total_loss = 0.0
    samples = 0
    with torch.no_grad():
        for x_inp in dataloader:
            X_t, noise, score, time = sde.run_forward_random_times(x_inp)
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
        print_every_batches: int,
        train_score: bool = False,
        *,
        val_dataloader: DataLoader,
        checkpoint_path,
        rolling_checkpoint_path=None,
        checkpoint_every: int = 1000,
        resume_state=None,
        run_config=None,
    ):
    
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
    best_val_loss = float('inf')
    best_epoch = 0
    best_model_state = None
    start_epoch = 0
    previous_seconds = 0.0
    if resume_state is not None:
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
        previous_seconds = resume_state["training_seconds"]
        restore_loader_states(resume_state["loader_states"], loaders)
        # A best-model file may have advanced past the rolling checkpoint before
        # interruption. Restore the best weights belonging to this saved epoch.
        atomic_save(best_model_state, checkpoint_path)
        restore_rng_state(resume_state["rng_state"])
    training_start = perf_counter()

    for epoch in range(start_epoch, n_epochs):
        model.train()
        for x_inp in dataloader:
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
            model, sde, dataloader, loss_function, device, train_score,
        ))
        avg_val_loss = _evaluate_loss(
            model, sde, val_dataloader, loss_function, device, train_score,
        )
        val_losses.append(avg_val_loss)
        print(f"Epoch {epoch + 1}: training MSE = {train_losses[-1]:.6f}, "
              f"validation MSE = {avg_val_loss:.6f}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            atomic_save(best_model_state, checkpoint_path)

        if (epoch + 1) % checkpoint_every == 0 or epoch + 1 == n_epochs:
            atomic_save({
                "format_version": 1,
                "completed_epoch": epoch + 1, "planned_epochs": n_epochs,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "train_losses": train_losses, "val_losses": val_losses,
                "best_val_loss": best_val_loss, "best_epoch": best_epoch,
                "best_model_state": best_model_state,
                "rng_state": rng_state(), "loader_states": loader_states(loaders),
                "data_signatures": signatures, "sde_settings": sde_settings(sde),
                "train_score": train_score, "run_config": run_config,
                "training_seconds": previous_seconds + perf_counter() - training_start,
            }, rolling_checkpoint_path)
            print(f"Saved rolling checkpoint after epoch {epoch + 1}: {rolling_checkpoint_path}")

    return model, train_losses, val_losses
