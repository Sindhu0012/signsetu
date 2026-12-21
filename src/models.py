import torch.nn as nn
import torch

class MLP(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(30 * 126, 512), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n))
    def forward(self, x):
        return self.net(x)

class GRUNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.gru = nn.GRU(126, 128, num_layers=2, batch_first=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n))
    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1])

class TransformerNet(nn.Module):
    def __init__(self, n, d=128):
        super().__init__()
        self.proj = nn.Linear(126, d)
        self.pos = nn.Parameter(torch.randn(1, 30, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=256,
                                           dropout=0.3, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, n))
    def forward(self, x):
        return self.head(self.enc(self.proj(x) + self.pos).mean(dim=1))

def build_model(name, n_classes):
    return {"mlp": MLP, "gru": GRUNet, "transformer": TransformerNet}[name](n_classes)
