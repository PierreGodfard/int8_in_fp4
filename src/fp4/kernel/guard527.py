"""Host-side checks for the serialized 527 service. Standard library only."""


def _integers(words, size, lo, hi, name):
    # Cast each word to a Python integer before doing any arithmetic. No
    # narrower NumPy operator is allowed to decide whether the gain fits.
    if words.size != size or words.dtype.kind not in "iu":
        raise ValueError("unexpected " + name + " layout")
    values = tuple(map(int, words.reshape(-1)))
    if any(not lo <= v <= hi for v in values):
        raise ValueError("out-of-domain " + name)
    return values


def check_mass(table):
    values = _integers(table, 769, 0, 2047, "mass")
    if table.dtype.name != "int32" or values[0] != 2047 or values[-1] != 0:
        raise ValueError("unexpected mass ABI, maximum or cutoff")


def check_layer(params, keys, gain9):
    classes = _integers(keys["class"], 32, 0, 22, "mass classes")
    c, = _integers(keys["C"], 1, 1, (1 << 23)-1, "mass multiplier")
    expected = tuple(c << (j+9) for j in classes)
    # s_span rounds (delta * C * 2**class) / 2**24. The FP4 route rounds
    # (delta * gain9) / 2**33 and clips the LUT index to its zero endpoint.
    if _integers(gain9, 32, 1, (1 << 32)-1, "mass gains") != expected:
        raise ValueError("gain does not agree with the enrolled C and classes")
    _integers(params["omix_m"], 8, -(1 << 31), (1 << 31)-1, "output multipliers")
    _integers(params["omix_shift"], 8, -8, 63, "output shifts")


class Budget:
    """Admit new resident scales and cuBLASLt plan keys, never evict pointers.

    One serialized service per visible GPU/process. Call reserve_scale only
    on a scale-cache miss before allocating memory. Each allocation is pinned
    until process exit because both plan descriptors and CUDA graphs can hold
    its address. If initialization fails we conservatively keep its reservation.
    """

    def __init__(self, scale_limit=1536 << 20, plan_limit=1024):
        self.scale_limit = scale_limit
        self.plan_limit = plan_limit
        self.scale_bytes = 0
        self.scale_count = 0
        self._plans = set()

    def reserve_scale(self, size):
        if size <= 0 or self.scale_bytes + size > self.scale_limit:
            raise RuntimeError("527 attention scale capacity exceeded")
        self.scale_bytes += size
        self.scale_count += 1

    def reserve_plans(self, item):
        # The exact two std::map keys passed by a525_run to a524_gemm.
        pair = {(item.mp, item.np, 768, item.qs, item.ks),
                (item.rp, 256, 2 * item.kp, item.ms, item.vs)}
        if len(self._plans) + len(pair - self._plans) > self.plan_limit:
            raise RuntimeError("527 attention plan capacity exceeded")
        self._plans.update(pair)

    def summary(self):
        return dict(scale_bytes=self.scale_bytes, scale_count=self.scale_count,
                    max_plan_count=len(self._plans), scale_limit=self.scale_limit,
                    plan_limit=self.plan_limit)
