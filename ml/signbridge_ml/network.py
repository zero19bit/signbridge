import torch
from torch import nn

class SignGRU(nn.Module):
    def __init__(self, input_dim: int, hidden: int, num_classes: int):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(input_dim, hidden, num_layers=2, batch_first=True, dropout=0.15, bidirectional=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Dropout(0.2), nn.Linear(hidden * 2, num_classes))

    def forward(self, x):
        x = self.norm(x)
        _, hidden = self.gru(x)
        representation = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        return self.head(representation)
