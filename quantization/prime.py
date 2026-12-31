"""Deterministic dyadic parameter overlay. All decisions use integer arithmetic."""
import numpy as np

MATRIX = ("q", "k", "v", "o", "gate", "up", "down", "head")
SITES = MATRIX + ("product", "q_rot", "k_rot", "omix")


def reduce_gain(m, s, drop):
    m = np.asarray(m, dtype=np.int64)
    return ((m + ((1 << drop) // 2)) >> drop), s - drop


def overlay(params, mode):
    if mode == "s":
        return params
    if mode not in ("prime", "exact", "short20"):
        raise ValueError("unknown format variant")
    if mode == "prime":
        mode = "short20"
    result = dict(params)
    for name in SITES:
        if name + "_m" not in params:
            continue
        m = np.asarray(params[name + "_m"], dtype=np.int64)
        s = np.asarray(params[name + "_shift"], dtype=np.int64)
        # Preserve the one shared matrix multiplier and its row ladder.
        # For vector gains each head/group has its own mantissa.
        shift_max = s.max() if m.ndim == 0 else s
        # Ordinary residual projections ask for two extra output bits.
        offset = 2 if name in ("o", "down") else 0
        need = np.maximum(shift_max - offset - 20, 0)
        lowbit = m & -m
        exact = np.asarray([int(v).bit_length()-1 for v in lowbit.flat],
                           dtype=np.int64).reshape(m.shape)
        trial = np.maximum(exact, need)
        rounded, _ = reduce_gain(m, s, trial)
        error = np.abs((rounded << trial) - m)
        # Bound the relative change to one part in 1024. Large-error sites
        # retain the full coefficient, even if their denominator stays long.
        use = (mode == "short20") & (error * 1024 <= m) & (rounded > 0)
        drop = np.where(use, trial, exact)
        m1, s1 = reduce_gain(m, s, drop)
        twos = np.asarray([int(v & -v).bit_length()-1 for v in m1.flat],
                          dtype=np.int64).reshape(m1.shape)
        result[name + "_m"], result[name + "_shift"] = m1 >> twos, s1 - twos
    return result
