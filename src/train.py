import os, json, argparse
import numpy as np
import torch, torch.nn as nn
from data_utils import load_dataset, safe_split
from models import build_model
from augment import augment

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["mlp", "gru", "transformer"], required=True)
p.add_argument("--epochs", type=int, default=80)
p.add_argument("--augment", action="store_true", help="augment training samples every epoch")
args = p.parse_args()

torch.manual_seed(0)
np.random.seed(0)
rng = np.random.default_rng(0)

X, y, words = load_dataset()
Xtr_np, Xte_np, ytr_np, yte_np = safe_split(X, y)   # TEMPORARY split, swapped for the official one later
Xtr, Xte = torch.tensor(Xtr_np), torch.tensor(Xte_np)
ytr, yte = torch.tensor(ytr_np), torch.tensor(yte_np)
print(f"model={args.model} | augment={args.augment} | train={len(Xtr)} test={len(Xte)} | classes={len(words)}")

model = build_model(args.model, len(words))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()

def accuracy(Xs, ys):
    model.eval()
    with torch.no_grad():
        return (model(Xs).argmax(1) == ys).float().mean().item()

for epoch in range(1, args.epochs + 1):
    model.train()
    perm = np.random.permutation(len(Xtr_np))
    for i in range(0, len(perm), 32):
        idx = perm[i:i + 32]
        xb = Xtr_np[idx]
        if args.augment:
            xb = np.stack([augment(s, rng) for s in xb])
        opt.zero_grad()
        loss_fn(model(torch.tensor(xb)), ytr[idx]).backward()
        opt.step()
    if epoch % 10 == 0 or epoch == args.epochs:
        print(f"epoch {epoch:3d} | train acc {accuracy(Xtr, ytr):.3f} | test acc {accuracy(Xte, yte):.3f}")

tag = args.model + ("_aug" if args.augment else "")
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
torch.save(model.state_dict(), f"models/{tag}.pt")
json.dump({"model": args.model, "augment": args.augment,
           "train_acc": accuracy(Xtr, ytr), "test_acc": accuracy(Xte, yte),
           "n_train": len(Xtr), "n_test": len(Xte), "epochs": args.epochs},
          open(f"results/{tag}.json", "w"), indent=2)
print(f"Saved models/{tag}.pt and results/{tag}.json")
