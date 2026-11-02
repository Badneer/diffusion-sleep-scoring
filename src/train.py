import torch
from torch import nn
from torch.utils.data import DataLoader
from .sde import ItoSDE

def _prepare_evaluation_data(sde, dataloader, seed):
    """Cache one diffusion realization per sample, in dataset order on CPU."""
    ordered_loader = DataLoader(
        dataloader.dataset, batch_size=dataloader.batch_size, shuffle=False,
        generator=torch.Generator().manual_seed(seed),
    )
    with torch.no_grad():
        x = torch.cat([batch for batch in ordered_loader]).cpu()
        X_t, noise, score, time = sde.run_forward_random_times(
            x, generator=torch.Generator().manual_seed(seed),
        )
    data = dict(seed=seed, X_t=X_t, noise=noise, score=score, time=time)
    if hasattr(dataloader.dataset, "indices"):
        data["indices"] = torch.as_tensor(dataloader.dataset.indices)
    return data


def _evaluate_loss(model, data, loss_function, device, train_score, batch_size):
    """Measure either split with fixed weights and BatchNorm running statistics."""
    model.eval()
    total_loss = 0.0
    samples = 0
    with torch.no_grad():
        for start in range(0, len(data["time"]), batch_size):
            end = start + batch_size
            X_t = data["X_t"][start:end].to(device)
            time = data["time"][start:end].to(device)
            model_pred = model(X_t, time)
            target = data["score" if train_score else "noise"][start:end]
            loss = loss_function(target.to(device), model_pred)
            total_loss += loss.item() * len(X_t)
            samples += len(X_t)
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
        evaluation_seed: int = 12345,
        evaluation_path=None,
    ):
    
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive")
    if len(dataloader) == 0 or len(val_dataloader) == 0:
        raise ValueError("Training and validation loaders must be nonempty")
    if dataloader.batch_size is None or val_dataloader.batch_size is None:
        raise ValueError("Fixed evaluation requires loaders with an explicit batch_size")
    evaluation_data = {
        "training": _prepare_evaluation_data(sde, dataloader, evaluation_seed),
        "validation": _prepare_evaluation_data(sde, val_dataloader, evaluation_seed + 1),
    }
    if evaluation_path is not None:
        torch.save(evaluation_data, evaluation_path)
    model = model.to(device)
    loss_function = nn.MSELoss(reduction='mean')
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(n_epochs):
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
            model, evaluation_data["training"], loss_function, device,
            train_score, dataloader.batch_size,
        ))
        avg_val_loss = _evaluate_loss(
            model, evaluation_data["validation"], loss_function, device,
            train_score, val_dataloader.batch_size,
        )
        val_losses.append(avg_val_loss)
        print(f"Epoch {epoch + 1}: training MSE = {train_losses[-1]:.6f}, "
              f"validation MSE = {avg_val_loss:.6f}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), checkpoint_path)

    return model, train_losses, val_losses
