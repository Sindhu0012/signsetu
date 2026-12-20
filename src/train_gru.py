import os, json
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
np.random.seed(0)

d = np.load("data/dataset.npz")
X, y = d["X"].astype(np.float32), d["y"]
words = json.load(open("data/words.json"))
print("Loaded:", X.shape, "| words:", len(words))

# Same TEMPORARY 80/20 split as the MLP, so the comparison is fair
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
Xtr, Xte = torch.tensor(Xtr), torch.tensor(Xte)
ytr, yte = torch.tensor(ytr), torch.tensor(yte)

class GRUNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.gru = nn.GRU(126, 128, num_layers=2, batch_first=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_classes))
    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1])

model = GRUNet(len(words))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(1, 81):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss_fn(model(Xtr[idx]), ytr[idx]).backward()
        opt.step()
    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            tr = (model(Xtr).argmax(1) == ytr).float().mean().item()
            te = (model(Xte).argmax(1) == yte).float().mean().item()
        print(f"epoch {epoch:3d} | train acc {tr:.3f} | test acc {te:.3f}")

os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/gru.pt")
print("Saved models/gru.pt")
