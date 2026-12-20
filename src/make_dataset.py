import os, json
import numpy as np
import pandas as pd
from normalize import normalize_keypoints

def out_name(path):
    return "data/keypoints/" + path.replace("/", "__").replace(" ", "_").rsplit(".", 1)[0] + ".npy"

df = pd.read_csv("data/include50_list.csv")
words = sorted(df["label"].unique())
w2i = {w: i for i, w in enumerate(words)}

X, y, paths = [], [], []
for _, r in df.iterrows():
    f = out_name(r["video_path"])
    if not os.path.exists(f):
        continue
    try:
        X.append(normalize_keypoints(np.load(f)))
    except Exception as e:
        print("Skipping broken file:", f, e)
        continue
    y.append(w2i[r["label"]])
    paths.append(r["video_path"])

X, y = np.stack(X).astype(np.float32), np.array(y)
np.savez("data/dataset.npz", X=X, y=y, paths=np.array(paths))
json.dump(words, open("data/words.json", "w"))
print(f"Saved {len(X)} videos | words present: {len(set(y))}/{len(words)}")
if len(set(y)) < len(words):
    print("WARNING: dataset incomplete, so accuracy is not meaningful yet.")
