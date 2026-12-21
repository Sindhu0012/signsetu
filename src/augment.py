import numpy as np

def _hands(x):
    return x.reshape(-1, 2, 21, 3).copy()

def mirror(x):
    """Flip left-right (for left-handed signers): flip x, swap the two hands."""
    h = _hands(x)
    present = h.any(axis=(2, 3))
    h[:, :, 0, 0] = np.where(present, 1.0 - h[:, :, 0, 0], 0.0)
    h[:, :, 1:, 0] = -h[:, :, 1:, 0]
    h = h[:, ::-1]
    return np.ascontiguousarray(h).reshape(x.shape[0], 126)

def rotate(x, max_deg=10, rng=None):
    rng = rng or np.random.default_rng()
    a = np.deg2rad(rng.uniform(-max_deg, max_deg))
    c, s = np.cos(a), np.sin(a)
    h = _hands(x)
    rel = h[:, :, 1:, :2].copy()
    h[:, :, 1:, 0] = rel[..., 0] * c - rel[..., 1] * s
    h[:, :, 1:, 1] = rel[..., 0] * s + rel[..., 1] * c
    return h.reshape(x.shape[0], 126)

def change_speed(x, lo=0.8, hi=1.2, rng=None):
    rng = rng or np.random.default_rng()
    T = x.shape[0]
    f = rng.uniform(lo, hi)
    pos = np.clip(np.round(np.arange(T) * f).astype(int), 0, T - 1)
    return x[pos]

def add_noise(x, std=0.01, rng=None):
    rng = rng or np.random.default_rng()
    return x + rng.normal(0, std, x.shape).astype(x.dtype) * (x != 0)

def augment(x, rng=None):
    rng = rng or np.random.default_rng()
    if rng.random() < 0.3:
        x = mirror(x)
    x = rotate(x, rng=rng)
    x = change_speed(x, rng=rng)
    x = add_noise(x, rng=rng)
    return x.astype(np.float32)

if __name__ == "__main__":
    x = np.load("data/test_clip_norm.npy")
    print("original:", x.shape)
    print("mirror twice == original:", np.allclose(mirror(mirror(x)), x))
    for name, fn in [("rotate", rotate), ("speed", change_speed), ("noise", add_noise), ("augment", augment)]:
        y = fn(x)
        print(f"{name:8s} shape {y.shape} | changed: {not np.allclose(x, y)}")
