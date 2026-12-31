"""Order 275 law A with the frozen integer table and test seed derivation."""
import ctypes
import hashlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
TABLE_SHA256 = "25852ac7cc83ba57701d1bc7d46c9197d14aa4af240a34d7313819c023908a28"
CUTOFF = 73728
VOCAB = 128256
TILES = (VOCAB + 1023) // 1024


def mass_table():
    table = (ROOT / "mass-a.u32le").read_bytes()
    if hashlib.sha256(table).hexdigest() != TABLE_SHA256:
        raise ValueError("law A table digest mismatch")
    return np.frombuffer(table, dtype="<u4")


def request_seeds(prompts):
    return [int.from_bytes(hashlib.sha256(b"work272/W1/seed/v1\0" + row.tobytes()).digest()[:8],
                           "little") for row in np.asarray(prompts, dtype="<i4")]


def draw(seed, position):
    data = b"FormatS/239/sample/A1\0" + seed.to_bytes(8, "little") + position.to_bytes(8, "little")
    return int.from_bytes(hashlib.shake_256(data).digest(8), "little")


def reference(words, table, seed, position):
    gaps = np.clip(int(words.max()) - words.astype(np.int64), 0, CUTOFF)
    end = np.cumsum(table[gaps], dtype=np.uint64)
    target = draw(seed, position) * int(end[-1]) >> 64
    return int(np.searchsorted(end, target, side="right"))


class LawA:
    def __init__(self):
        self.table = torch.from_numpy(mass_table().astype(np.int32)).cuda()
        self.lib = ctypes.CDLL(str(ROOT / "liblaw_a.so"))
        self.select = self.lib.sample_a
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.select.argtypes = [ptr] * 6 + [integer, ptr, integer, ptr]
        self.select.restype = integer

    def __call__(self, ids, words, seeds, position, offset, sums):
        maxima = words.gather(1, ids[:, None]).squeeze(1).contiguous()
        error = self.select(words.data_ptr(), maxima.data_ptr(), sums.data_ptr(),
                            self.table.data_ptr(), seeds.data_ptr(), position.data_ptr(),
                            offset, ids.data_ptr(), len(words),
                            torch.cuda.current_stream().cuda_stream)
        if error:
            raise RuntimeError(f"law A CUDA selector failed: {error}")
        return ids
