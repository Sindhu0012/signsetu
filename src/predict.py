import re
import torch
from models import build_model

THRESHOLD = 0.70

def clean_word(label):
    """'48. Hello' -> 'Hello'"""
    return re.sub(r"^\d+\.\s*", "", label)

def load_model(name, n_classes):
    m = build_model(name, n_classes)
    m.load_state_dict(torch.load(f"models/{name}.pt", map_location="cpu"))
    m.eval()
    return m

def predict(model, x, words, threshold=THRESHOLD):
    """x: (30,126) normalized keypoints.
    Returns (word, confidence), or (None, confidence) when not sure enough."""
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(x, dtype=torch.float32).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    conf = conf.item()
    if conf < threshold:
        return None, conf
    return clean_word(words[idx.item()]), conf
