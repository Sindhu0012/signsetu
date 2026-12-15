import numpy as np

def normalize_keypoints(arr):
    """arr: (frames, 126) -> same shape.
    Per hand: dot 0 (wrist) keeps its absolute screen position,
    the other 20 dots become 'relative to wrist', divided by hand size."""
    out = arr.reshape(-1, 2, 21, 3).copy()
    for f in range(out.shape[0]):
        for h in range(2):
            hand = out[f, h]
            if not hand.any():          # hand not detected -> stays zeros
                continue
            wrist = hand[0].copy()
            size = np.linalg.norm(hand[9, :2] - wrist[:2])  # wrist -> middle finger base
            if size < 1e-6:
                size = 1.0
            hand[1:] = (hand[1:] - wrist) / size
            hand[0] = wrist
    return out.reshape(arr.shape[0], 126)

if __name__ == "__main__":
    raw = np.load("data/test_clip.npy")
    norm = normalize_keypoints(raw)
    np.save("data/test_clip_norm.npy", norm)
    print("raw shape:", raw.shape, "| normalized shape:", norm.shape)
    print("raw   first non-zero frame, dots 1-3:", raw[raw.any(axis=1)][0][3:12].round(3))
    print("norm  first non-zero frame, dots 1-3:", norm[norm.any(axis=1)][0][3:12].round(3))
