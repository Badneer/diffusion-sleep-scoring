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
        train_score: bool = False
    ):
    
    model.train()
    model = model.to(device)
    loss_function = nn.MSELoss(reduction='mean')
    running_loss_list = []
    
    for epoch in range(n_epochs):
        print(f"Epoch: {epoch}")
        running_loss = 0.0
        for idx, x_inp in enumerate(dataloader):
            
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

            # print statistics
            running_loss += loss.detach().item()

            # Archive the running loss every print_every_batches
            '''if (idx+1) % print_every_batches == 0:
                avg_loss = running_loss/print_every_batches
                running_loss_list.append(avg_loss)
                running_loss = 0.0
                print(avg_loss)'''

        avg_epoch_loss = running_loss/len(dataloader)
        print(f"Epoch {epoch} average loss: {avg_epoch_loss}")

        running_loss_list.append(avg_epoch_loss)

    return model,running_loss_list
