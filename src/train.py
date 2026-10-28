import torch
from torch import nn
from torch.utils.data import DataLoader
from .sde import ItoSDE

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
        checkpoint_path
    ):
    
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive")
    if len(dataloader) == 0 or len(val_dataloader) == 0:
        raise ValueError("Training and validation loaders must be nonempty")
    model = model.to(device)
    loss_function = nn.MSELoss(reduction='mean')
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0
        train_samples = 0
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

            running_loss += loss.detach().item() * len(x_inp)
            train_samples += len(x_inp)

        train_losses.append(running_loss / train_samples)

        model.eval()
        validation_loss = 0.0
        val_samples = 0
        with torch.no_grad():
            for x_inp in val_dataloader:
                X_t, noise, score, time = sde.run_forward_random_times(x_inp)
                model_pred = model(X_t.to(device), time.to(device))
                target = score if train_score else noise
                loss = loss_function(target.to(device), model_pred)
                validation_loss += loss.item() * len(x_inp)
                val_samples += len(x_inp)

        avg_val_loss = validation_loss / val_samples
        val_losses.append(avg_val_loss)
        print(f"Epoch {epoch + 1}: training MSE = {train_losses[-1]:.6f}, "
              f"validation MSE = {avg_val_loss:.6f}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), checkpoint_path)

    return model, train_losses, val_losses
