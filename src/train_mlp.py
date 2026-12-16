import os, json
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from normalize import normalize_keypoints

torch.manual_seed(0)
np.random.seed(0)

def out_name(path):
    return "data/keypoints/" + path.replace("/", "__").replace(" ", "_").rsplit(".", 1)[0] + ".npy"

df = pd.read_csv("data/include50_list.csv")
words = sorted(df["label"].unique())
w2i = {w: i for i, w in enumerate(words)}

X, y = [], []
for _, r in df.iterrows():
    f = out_name(r["video_path"])
    if os.path.exists(f):
        X.append(normalize_keypoints(np.load(f)))
        y.append(w2i[r["label"]])
X, y = np.stack(X).astype(np.float32), np.array(y)
print("Loaded:", X.shape, "| words:", len(words))
np.savez("data/dataset.npz", X=X, y=y)
json.dump(words, open("data/words.json", "w"))

# TEMPORARY split (80/20). We swap to the official INCLUDE-50 split later for the paper comparison.
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
Xtr, Xte = torch.tensor(Xtr), torch.tensor(Xte)
ytr, yte = torch.tensor(ytr), torch.tensor(yte)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(30 * 126, 512), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(256, len(words)),
)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(1, 81):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            tr = (model(Xtr).argmax(1) == ytr).float().mean().item()
            te = (model(Xte).argmax(1) == yte).float().mean().item()
        print(f"epoch {epoch:3d} | train acc {tr:.3f} | test acc {te:.3f}")

os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/mlp.pt")
print("Saved models/mlp.pt")
