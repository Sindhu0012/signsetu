import json
import numpy as np
from sklearn.model_selection import train_test_split

def load_dataset(path="data/dataset.npz", words_path="data/words.json"):
    d = np.load(path)
    return d["X"].astype(np.float32), d["y"], json.load(open(words_path))

def safe_split(X, y, test_size=0.2, seed=42):
    """Stratified split, but words with only 1 video go to train instead of crashing."""
    counts = np.bincount(y, minlength=y.max() + 1)
    rare = np.isin(y, np.where(counts < 2)[0])
    Xtr, Xte, ytr, yte = train_test_split(
        X[~rare], y[~rare], test_size=test_size, stratify=y[~rare], random_state=seed)
    return (np.concatenate([Xtr, X[rare]]), Xte,
            np.concatenate([ytr, y[rare]]), yte)
