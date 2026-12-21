import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from data_utils import load_dataset, safe_split
from models import build_model
from predict import clean_word

THRESHOLD = 0.70
X, y, words = load_dataset()
_, Xte, _, yte = safe_split(X, y)
Xte_t = torch.tensor(Xte)
os.makedirs("results", exist_ok=True)

rows = []
for name in ["mlp", "gru", "transformer"]:
    path = f"models/{name}.pt"
    if not os.path.exists(path):
        print("skipping", name, "(no saved model)")
        continue
    model = build_model(name, len(words))
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(Xte_t), dim=1).numpy()
    pred, conf = probs.argmax(1), probs.max(1)

    answered = conf >= THRESHOLD
    wrong = pred != yte
    acc = (pred == yte).mean()
    acc_ans = (pred[answered] == yte[answered]).mean() if answered.any() else float("nan")
    prevented = int((wrong & ~answered).sum())
    rows.append((name, acc, answered.mean(), acc_ans, prevented, int(wrong.sum())))

    cm = confusion_matrix(yte, pred, labels=range(len(words)))
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, cmap="Blues", xticklabels=[clean_word(w) for w in words],
                yticklabels=[clean_word(w) for w in words])
    plt.title(f"Confusion matrix: {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"results/confusion_{name}.png", dpi=120)
    plt.close()

    np.fill_diagonal(cm, 0)
    top = np.dstack(np.unravel_index(np.argsort(cm.ravel())[::-1][:3], cm.shape))[0]
    print(f"\n{name}: most confused pairs (actual -> predicted)")
    for a, b in top:
        if cm[a, b] > 0:
            print(f"   {clean_word(words[a])} -> {clean_word(words[b])}  ({cm[a, b]}x)")

lines = ["| Model | Test acc | Answered (conf>=70%) | Acc when answered | Wrong answers blocked |",
         "|---|---|---|---|---|"]
for n, a, cov, aa, pv, wr in rows:
    lines.append(f"| {n} | {a*100:.1f}% | {cov*100:.0f}% | {aa*100:.1f}% | {pv} of {wr} |")
open("results/summary.md", "w").write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
