import torch
from torch import nn
from torch.nn import functional as F

class FullConnectedScoreModel(nn.Module):
    def __init__(self, data_dim: int, hidden_dim: int = 2048, n_hidden_layers: int = 2,
                 num_classes: int = 0):
        super(FullConnectedScoreModel, self).__init__()
        self.num_classes = num_classes

        # Input layer
        self.input_layer = nn.Linear(data_dim+1+num_classes, hidden_dim)
        self.input_batch_norm = nn.BatchNorm1d(hidden_dim)

        # Hidden layers
        self.hidden_layers = nn.ModuleList()
        for _ in range(n_hidden_layers):
            layer = nn.Linear(hidden_dim, hidden_dim)
            batch_norm = nn.BatchNorm1d(hidden_dim)
            self.hidden_layers.append(nn.Sequential(layer, batch_norm))

        # Output layer
        self.output_layer = nn.Linear(hidden_dim, data_dim)

    def forward(self, x, t, y=None):
        x_conc_t = torch.concat([x,t.unsqueeze(1)],axis=1)
        if self.num_classes > 0:
            if y is None:
                condition = x.new_zeros((x.shape[0], self.num_classes))
            elif y.ndim == 2:
                if y.shape != (x.shape[0], self.num_classes):
                    raise ValueError("Condition must have shape (batch_size, num_classes)")
                condition = y.to(device=x.device, dtype=x.dtype)
            else:
                condition = F.one_hot(y.to(device=x.device, dtype=torch.long),
                                      num_classes=self.num_classes).to(dtype=x.dtype)
            x_conc_t = torch.cat([x_conc_t, condition], dim=1)
        x = F.relu(self.input_batch_norm(self.input_layer(x_conc_t)))

        for hidden_layer in self.hidden_layers:
            x = F.relu(hidden_layer(x))

        return self.output_layer(x)
