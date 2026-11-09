import torch
import matplotlib.pyplot as plt
from torch import Tensor
from .sde import ItoSDE

@torch.no_grad()
def run_backwards(model: torch.nn.Module, sde: ItoSDE, x_start: Tensor, device, train_score, n_steps: int = 10, plot_evolution: bool = True,
                  *, y=None, w: float = 1.0, reverse_noise=None):
    """Reverse diffusion, optionally guiding noise predictions with class labels.

    y has one integer label per trajectory; None keeps unconditional sampling.
    reverse_noise may supply standard Gaussian draws of shape
    (n_steps, *x_start.shape) to compare guidance scales using identical noise.
    """
    model = model.to(device)
    model.eval()
    if y is not None:
        if train_score:
            raise ValueError("CFG sampling requires train_score=False")
        if getattr(model, "num_classes", 0) <= 0:
            raise ValueError("CFG sampling requires a class-conditioned model")
        if y.shape != (x_start.shape[0],):
            raise ValueError("y must contain one class label per trajectory")
        y = y.to(device)
    
    #Number of trajectories, dimension of data:
    n_traj = x_start.shape[0]
    ndim = x_start.dim()-1

    #Compute time grid for discretization and step size:
    time_grid = torch.linspace(sde.T_max,0,n_steps+1)
    step_size =torch.abs(time_grid[0]-time_grid[1])

    #Compute the random drift at every time point:
    random_drift_grid = sde.g_random(time_grid[:-1])
    
    #Sample random drift at every time point:
    if reverse_noise is None:
        noise = torch.randn(size=(n_steps,*list(x_start.shape)))
    else:
        if reverse_noise.shape != (n_steps, *x_start.shape):
            raise ValueError("reverse_noise must have shape (n_steps, *x_start.shape)")
        noise = reverse_noise
    random_drift_grid_sample = torch.sqrt(step_size) * noise * random_drift_grid.view(-1,*[1]*(ndim+1))
    
    #Initialize list of trajectory:
    x_traj = [x_start]

    if plot_evolution:
        fig, axs = plt.subplots(1,n_steps,figsize=(6*n_steps,6),squeeze=False)
        axs = axs.ravel()

    
    for idx in range(n_steps):
        
        #Get last location and time
        x = x_traj[idx]
        t = time_grid[idx]
        time_vec = t.repeat(n_traj)
        
        #Deterministic drift: f(X_,t)
        determ_drift = step_size*sde.f_drift(x,time_vec)

        #Get random drift:
        random_drift_sample = random_drift_grid_sample[idx]

        #Get noise estimates:
        if y is None:
            model_estimate = model(x.to(device),time_vec.to(device)).detach().cpu()
        else:
            eps_cond = model(x.to(device), time_vec.to(device), y)
            eps_uncond = model(x.to(device), time_vec.to(device), y=None)
            model_estimate = (eps_uncond + w * (eps_cond - eps_uncond)).cpu()

        if train_score:
            score_estimates = model_estimate
        else:
            denominator = torch.clip(sde.cond_std(None, time_vec),0.01)
            if len(model_estimate.shape) == 4:
                score_estimates = -model_estimate/denominator[:,None,None,None]
            else:
                score_estimates = -model_estimate/denominator[:,None]

        #Correction term: g^2 * score estimate
        g_squared = (random_drift_grid[idx]**2).repeat(n_traj)
        correction_term = (step_size*ItoSDE._mult_first_dim(g_squared,score_estimates))
        
        #Compute next step:
        change = (correction_term - determ_drift) + random_drift_sample
        next_step = x + change

        #print every 50 steps:
        if (idx + 1) % 50 == 0  or idx == n_steps - 1:
            print(f"Step {idx}/{n_steps}: max change={change.abs().max().item():.4f}, max next step={next_step.abs().max().item():.4f}")
            print(f"Mean deterministic change: {(x * (correction_term - determ_drift)).mean().item()}")
            mean_energy = next_step.square().mean().item()
            print(f"Mean energy: {mean_energy:.4f}")

        #Save step:
        x_traj.append(next_step)

        if plot_evolution:
            axs[idx].scatter(next_step[:,0],next_step[:,1])
            axs[idx].quiver(next_step[:,0],next_step[:,1],change[:,0],change[:,1])
            axs[idx].set_xlim(-2.0,2.0)
            axs[idx].set_ylim(-2.0,2.0)
            axs[idx].set_title(f"Step={idx}")
            
    output = torch.stack(x_traj)
    return output,time_grid
