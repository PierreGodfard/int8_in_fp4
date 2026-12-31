"""Checkpoint I/O, rotary frequencies and signed Hadamard transforms."""
from pathlib import Path
import json

import numpy as np
import torch
from safetensors import safe_open

SEED = 2391209


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        self.index = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self.config = json.loads((self.path / "config.json").read_text())

    def read(self, name, rows=None):
        with safe_open(str(self.path / self.index[name]), framework="pt", device="cpu") as f:
            if rows is None:
                return f.get_tensor(name).float().numpy()
            return f.get_slice(name)[rows].float().numpy()



def fwht(x, block, sign=None):
    """Unnormalised Sylvester transform. Input dtype determines accumulator dtype."""
    y = np.ascontiguousarray(x).reshape(-1, block).copy()
    if sign is not None:
        y *= sign
    n = 1
    while n < block:
        pair = y.reshape(-1, 2, n)
        left = pair[:, 0].copy()
        pair[:, 0] += pair[:, 1]
        pair[:, 1] = left - pair[:, 1]
        n *= 2
    return y.reshape(x.shape)


def rope_freq(config):
    d = config["hidden_size"] // config["num_attention_heads"]
    f = config["rope_theta"] ** (-np.arange(0, d, 2, dtype=np.float64) / d)
    r = config["rope_scaling"]
    wave = 2 * np.pi / f
    low, high = r["low_freq_factor"], r["high_freq_factor"]
    original, factor = r["original_max_position_embeddings"], r["factor"]
    blend = np.clip((original / wave - low) / (high - low), 0., 1.)
    return f * (blend + (1. - blend) / factor)


def signs(b):
    g = torch.Generator().manual_seed(1234 + b)
    return (torch.randint(0, 2, (b,), generator=g).numpy() * 2 - 1).astype(np.int8)


def rotate(x, block):
    return fwht(x, block, signs(block)) * np.float32(block ** -.5)
