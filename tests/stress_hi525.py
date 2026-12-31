"""Odd-unit high/low PV range probes for the B300 work 525 layer.

With --cpu, verify the full integer witnesses without importing PyTorch.
"""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
COMMON = 2012
BOS_MASS = 2047
GAIN_BITS = 1 << 31


@dataclass(frozen=True)
class Case:
    context: int
    bank: str
    rare_mass: int
    rare_key: int
    perturbation: int
    bos_value: int
    multiplier: int
    shift: int
    want_partial: int
    want_output: int
    want_neighbor: int


# Two output controls per bank/context expose either adjacent even partial.
CASES = (
    Case(16384, "high", 65, 0, -1, 347, 407, 17, -4194047, -101, -102),
    Case(16384, "high", 65, 16383, 1, 31, 435, 17, -4194047, -109, -108),
    Case(8192, "high", 65, 0, -1, 16, 423, 17, -2096895, -105, -106),
    Case(8192, "high", 65, 8191, 1, -16, 427, 17, -2096895, -107, -106),
    Case(8192, "low", 1, 0, -1, 16345, 55, 17, 2359009, -13, -14),
    Case(8192, "low", 1, 8191, 1, -709, 597, 18, 2359009, -75, -74),
)


def rounded(value, shift):
    return (value + (1 << (shift - 1))) >> shift


def index(peak, score, gain):
    return min(768, (int(peak - score) * gain + (1 << 32)) >> 33)


def mass_table(case):
    return [BOS_MASS] + [COMMON]*32 + [case.rare_mass]*32 + [0]*704


def split_mass(mass):
    # Removing the two balanced low digits leaves the high radix-8 pair.
    high = ((mass + 4)//8 + 4)//8
    return mass - 64*high, high


def reference(case):
    """Independent integer oracle for the one query and first value dimension."""
    table = mass_table(case)
    assert len(table) == 769 and all(0 <= m <= 2047 for m in table)
    assert all(a >= b for a, b in zip(table, table[1:]))
    q = 127
    scores = (rounded(q*16, 4), q*0, q*(-1))
    peak = max(scores)
    assert tuple(index(peak, score, GAIN_BITS) for score in scores) == (0, 32, 64)
    bos, common, rare = [table[index(peak, score, GAIN_BITS)] for score in scores]
    common_low, common_high = split_mass(common)
    rare_low, rare_high = split_mass(rare)
    leading_low = -8 * (case.context - 1)*common_low + rare_low
    leading_high = -8 * (case.context - 1)*common_high + rare_high
    ordinary_sum = -8 * (case.context - 1)*common + rare
    assert leading_low + 64*leading_high == ordinary_sum
    denominator = bos + (case.context - 1)*common + rare
    assert 2047 <= denominator <= 2047*(case.context + 1)
    reciprocal = (1 << 31)//denominator

    def output(sum_pv):
        numerator = bos*case.bos_value + 16*sum_pv
        intermediate = rounded(numerator*reciprocal, 23)
        return rounded(intermediate*case.multiplier, case.shift)

    actual = output(ordinary_sum)
    factor = 64 if case.bank == "high" else 1
    neighbor = output(ordinary_sum + factor*case.perturbation)
    partial = leading_high if case.bank == "high" else leading_low
    assert partial == case.want_partial and partial % 2
    assert actual == case.want_output and neighbor == case.want_neighbor
    assert -127 <= actual <= 127 and -127 <= neighbor <= 127 and actual != neighbor
    return dict(low=leading_low, high=leading_high, reciprocal=reciprocal,
                partial=partial, output=actual, neighbor_output=neighbor,
                neighbor_partial=partial + case.perturbation)


def report(case, expected, outcome):
    return dict(context=case.context, bank=case.bank, rare_key=case.rare_key,
                rare_mass=case.rare_mass, expected=expected, **outcome)


def run_cuda(out, kernel_dir):
    import torch

    if not __debug__ or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() not in ((10, 3),(10, 0)):
        raise RuntimeError("Run with assertions enabled and one visible B200 or B300")
    kernel_dir = kernel_dir.resolve(strict=True)
    out.mkdir()
    os.environ["ATTN525_DIR"] = str(out.resolve())
    sys.path.insert(0, str(kernel_dir))
    import attn525

    if Path(attn525.__file__).resolve() != kernel_dir / "attn525.py":
        raise RuntimeError("unexpected staged attn525 module")

    def fill(shape, value, dtype=torch.int32):
        return torch.full(shape, value, device="cuda", dtype=dtype)

    for case in CASES:
        expected = reference(case)
        n = case.context
        rare_key = case.rare_key
        record = fill((1,n,8,160), 0, torch.uint8)
        record[0,:,:,96] = 8  # low V4 nibble represents -8
        record[0,rare_key,:,0] = 15
        record[0,rare_key,:,64] = 3  # with low nibble 15: signed K6 is -1
        record[0,rare_key,:,96] = 1
        query = fill((1,32,128), 0, torch.int8)
        query[:,:,0] = 127
        k0 = fill((1,8,128), 0, torch.int16)
        k0[:,:,0] = 16
        v0 = fill((1,8,128), 0, torch.int16)
        v0[:,:,0] = case.bos_value
        gain = fill((32,), -(1 << 31))
        table = torch.tensor(mass_table(case), dtype=torch.int32, device="cuda")
        scores = fill((n,), 0, torch.float32)
        scores[rare_key] = -127
        masses = fill((n,), COMMON, torch.int16)
        masses[rare_key] = case.rare_mass
        want = torch.zeros_like(query)
        want[:,:,0] = expected["output"]
        output = want.bitwise_not()
        audit = fill((257,), 0, torch.int64)
        seen = []

        def check(event, **data):
            assert data["n"] == n and data["rows"] == 4 and data["offset"] == 0
            if event == "qk":
                assert bool((data["scores"][:4,:n] == scores).all())
            elif event == "mass":
                assert bool((data["masses"] == masses).all())
                assert bool((data["bos"][:,0] == BOS_MASS).all())
                assert bool((data["bos"][:,1] == expected["reciprocal"]).all())
            elif event == "pv":
                result = data["products"]
                assert bool((result[:4,0] == expected["low"]).all())
                assert bool((result[4:8,0] == expected["high"]).all())
                assert bool((result[:8,1:] == 0).all())
                seen.append(data["head"])
            else:
                raise ValueError(f"unexpected debug callback {event}")

        attn525.prefill525(record,query,k0,v0,gain,table,fill((32,), case.multiplier),
                          fill((32,), case.shift),output,audit,fill((1,), n),n,1,check=check)
        assert seen == list(range(8)) and torch.equal(output, want) and not bool(audit.any())
        receipt = report(case,expected,dict(device=torch.cuda.get_device_name(), passed=True))
        with (out/"stress_hi.jsonl").open("a") as handle:
            print(json.dumps(receipt), file=handle)
        print(json.dumps(receipt), flush=True)
    (out/"passed").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("--kernel-dir", type=Path, default=HERE.parent/"src/fp4/kernel")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions must be enabled")
    if args.cpu:
        for case in CASES:
            print(json.dumps(report(case,reference(case),dict(cpu_passed=True))))
    elif args.out is None:
        parser.error("supply an output directory or --cpu")
    else:
        run_cuda(args.out, args.kernel_dir)


if __name__ == "__main__":
    main()
