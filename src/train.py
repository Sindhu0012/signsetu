import os, json, argparse
import numpy as np
import torch, torch.nn as nn
from data_utils import load_dataset, safe_split

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["mlp", "gru", "transformer"], required=True)
p.add_argument("--epochs", type=int, default=80)
args = p.parse_args()

torch.manual_seed(0)
np.random.seed(0)

X, y, words = load_dataset()
Xtr, Xte, ytr, yte = safe_split(X, y)   # TEMPORARY split, swapped for the official one later
Xtr, Xte = torch.tensor(Xtr), torch.tensor(Xte)
ytr, yte = torch.tensor(ytr), torch.tensor(yte)
print(f"model={args.model} | train={len(Xtr)} test={len(Xte)} | classes={len(words)}")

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

model = {"mlp": MLP, "gru": GRUNet, "transformer": TransformerNet}[args.model](len(words))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()

def accuracy(Xs, ys):
    model.eval()
    with torch.no_grad():
        return (model(Xs).argmax(1) == ys).float().mean().item()

for epoch in range(1, args.epochs + 1):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss_fn(model(Xtr[idx]), ytr[idx]).backward()
        opt.step()
    if epoch % 10 == 0 or epoch == args.epochs:
        print(f"epoch {epoch:3d} | train acc {accuracy(Xtr, ytr):.3f} | test acc {accuracy(Xte, yte):.3f}")

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
torch.save(model.state_dict(), f"models/{args.model}.pt")
json.dump({"model": args.model, "train_acc": accuracy(Xtr, ytr), "test_acc": accuracy(Xte, yte),
           "n_train": len(Xtr), "n_test": len(Xte), "epochs": args.epochs},
          open(f"results/{args.model}.json", "w"), indent=2)
print(f"Saved models/{args.model}.pt and results/{args.model}.json")
