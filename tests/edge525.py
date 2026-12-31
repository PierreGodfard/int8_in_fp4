"""Standalone synthetic FP4 attention rails and nonperiodic padded-tail check."""

import argparse
from array import array
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
import json
from operator import mul
import os
from pathlib import Path
import random
import sys


HERE = Path(__file__).resolve().parent
HEADS, LANES, RECORD = 8, 128, 160
COLS = (0, 1, 2, 31, 63, 64, 95, 126, 127)
TABLE = tuple(int(2047 * 2**(-i/64) + .5) for i in range(769))


@dataclass
class Fixture:
    name: str
    n: int
    width: int
    capacity: int
    cache: bytearray
    patterns: list
    k0: list
    v0: list
    gain: int
    table: tuple
    active: tuple
    rail: int | None = None
    sweep: bool = False

    @property
    def first(self):
        return self.n + 1 - self.width


def sparse(*terms):
    return tuple((d, x) for d, x in terms if x)


def pack_record(keys, values):
    low = [((keys[i]&15)|((keys[i+1]&15)<<4)) for i in range(0,128,2)]
    high = [sum(((keys[i+j]>>4)&3)<<(2*j) for j in range(4)) for i in range(0,128,4)]
    packed = [((values[i]&15)|((values[i+1]&15)<<4)) for i in range(0,128,2)]
    return bytes(low + high + packed)


def rail_fixture(width, spot):
    n, cap = 16352, 16384
    regular = bytearray(RECORD)
    regular[96] = 8
    rare = bytearray(RECORD)
    rare[0] = rare[96] = 1
    cache = bytearray(regular*(n*HEADS) + b"\xa5"*((cap-n)*HEADS*RECORD))
    cache[spot*HEADS*RECORD:(spot+1)*HEADS*RECORD] = rare*HEADS
    rows = [sparse((0, -128), (1, 127))]*(4*width)
    key = [-16] + [0]*127
    table = (2047,) + (2012,)*32 + (1,)*32 + (0,)*(769-65)
    return Fixture(f"rail-{width}-{spot}",n,width,cap,cache,[rows]*HEADS,
                   [key]*HEADS,[[0]*128]*HEADS,1<<31,table,(0,),spot)


def sweep_fixture():
    n, cap = 256, 257
    active = (0, 1, 63, 127)
    cache = bytearray(b"\xa5"*(cap*HEADS*RECORD))
    patterns = []
    for head in range(HEADS):
        patterns.append([sparse((0, (t+17*h+11*head)%256-128))
                         for t in range(n) for h in range(4)])
        for j in range(n):
            key, value = [0]*128,[0]*128
            key[0] = (j+3*head)%64-32
            for d in active:
                value[d] = (j*7+head*11+d)%16-8
            address = (j*HEADS+head)*RECORD
            cache[address:address+RECORD] = pack_record(key,value)
    return Fixture("signed-byte-sweep",n,n,cap,cache,patterns,[[0]*128]*HEADS,
                   [[0]*128]*HEADS,1<<27,TABLE,active,sweep=True)


def odd_fixture():
    n, width, cap = 16321, 65, 16384
    generator = random.Random(525321)
    cache = bytearray(generator.randbytes(cap*HEADS*RECORD))
    patterns,keys,values = [],[],[]
    for head in range(HEADS):
        a = sparse((0,-128),(1+head,127),(64+head,-91),(127,71))
        b = sparse((0,-128),(9+head,-119),(63-head,127),(96+head,1))
        patterns.append([a,b,a,b]*width)
        keys.append([-8192]+[0]*127)
        value = [generator.randrange(-1024,1024) for _ in range(128)]
        value[:2] = [-32768,32767]
        values.append(value)
    # Force a nonzero multiplication at the negative byte and key rails.
    cache[0] &= 0xf0
    cache[64] = (cache[64]&0xfc)|2
    assert len(set(cache[i:i+4].hex() for i in range(0,n*HEADS*RECORD,HEADS*RECORD))) > n-100
    return Fixture("odd-nonperiodic",n,width,cap,cache,patterns,keys,values,1<<26,
                   TABLE,tuple(range(128)))


def fixtures():
    for width in (1,512):
        for spot in (0,8176,16351):
            yield rail_fixture(width,spot)
    yield sweep_fixture()
    yield odd_fixture()


def rs(value, shift):
    return (value+(1<<(shift-1)))//(1<<shift)


def key_at(record, d):
    raw = ((record[d//2]>>(4*(d%2)))&15) + 16*((record[64+d//4]>>(2*(d%4)))&3)
    return raw-64 if raw>=32 else raw


def value_at(record, d):
    raw = (record[96+d//2]>>(4*(d%2)))&15
    return raw-16 if raw>=8 else raw


def leading(value):
    return (-1 if value < 0 else 1)*max(x for x in (0,1,2,3,4,6,8) if x<=abs(value))


def operands(case):
    query = bytearray(case.width*4096)
    for head,patterns in enumerate(case.patterns):
        for r,pattern in enumerate(patterns):
            start = (r//4*32+4*head+r%4)*128
            for d,x in pattern:
                query[start+d] = x&255
    return query


def audit_rows(width):
    rows = 4*width
    return {0,1,2,3,rows//2,rows-2,rows-1}


def oracle_head(case, head, truth):
    records = [memoryview(case.cache)[(j*HEADS+head)*RECORD:(j*HEADS+head+1)*RECORD]
               for j in range(case.n)]
    patterns = defaultdict(list)
    for r,pattern in enumerate(case.patterns[head]):
        patterns[pattern].append(r)
    vals = {d:[value_at(rec,d) for rec in records] for d in case.active}
    key_dims = {d for pattern in patterns for d,_ in pattern}
    key_components = {d:[key_at(rec,d) for rec in records] for d in key_dims}
    peaks_and_partials = {}
    sampled_rows = audit_rows(case.width)
    all_scores = [None]*(4*case.width) if case.sweep else None
    clips = 0
    for pattern,rows in patterns.items():
        if not pattern:
            scores = [0]*case.n
        else:
            scores = [sum(x*key_components[d][j] for d,x in pattern) for j in range(case.n)]
        s0 = rs(sum(x*case.k0[head][d] for d,x in pattern),4)
        # Share only rows with the same query and exactly the same causal peak.
        buckets = defaultdict(list)
        peak, previous = s0,0
        for r in rows:
            live = case.first + r//4
            if previous<live:
                peak = max(peak,max(scores[previous:live]))
            previous = live
            buckets[peak].append((r,live))
            if all_scores is not None:
                all_scores[r] = scores
        for peak,group in buckets.items():
            def mass(score):
                # Python integers are unbounded. This is the direct rounded
                # unsigned high-word index, before the LUT cap.
                idx = ((peak-score)*case.gain + (1<<32))//(1<<33)
                return case.table[min(idx,768)]

            last = group[-1][1]
            masses = [mass(s) for s in scores[:last]]
            m0 = mass(s0)
            base = group[0][1]
            prefix = masses[:base]
            numerator = {d:sum(map(mul,prefix,v[:base])) for d,v in vals.items()}
            denom = m0 + sum(prefix)
            for r,live in group:
                for j in range(base,live):
                    mw = masses[j]
                    for d,values in vals.items():
                        numerator[d] += mw*values[j]
                    denom += mw
                base = live
                recip = (1<<31)//denom
                start = (r//4*32+4*head+r%4)*128
                for d,v0 in enumerate(case.v0[head]):
                    y = rs(rs((16*numerator.get(d,0)+m0*v0)*recip,23)*101,15)
                    clips += abs(y)>127
                    truth[start+d] = min(127,max(-127,y))&255
                if r in sampled_rows:
                    real = masses[:live]
                    high = [((m+4)//8+4)//8 for m in real]
                    low = [m-64*a for m,a in zip(real,high,strict=True)]
                    pv = []
                    for d in COLS:
                        if d not in vals:
                            pv.append((0,0,0,0))
                            continue
                        v = vals[d][:live]
                        first = [leading(x) for x in v]
                        tail = [x-a for x,a in zip(v,first,strict=True)]
                        pv.append(tuple(sum(map(mul,weight,data))
                                        for weight,data in ((low,first),(high,first),(low,tail),(high,tail))))
                    peaks_and_partials[r] = (scores,real+[0]*(case.n-live),(m0,recip),pv)
    return dict(rows=peaks_and_partials,scores=all_scores,clips=clips)


def reference(case):
    truth = bytearray(case.width*4096)
    expected = [oracle_head(case,head,truth) for head in range(HEADS)]
    clips = sum(x["clips"] for x in expected)
    if case.rail is not None:
        # Independent count check for the odd partial and exact saturation
        # behavior, including a rare key still masked by the causal prefix.
        for r, (_, _, (m0, inv), pv) in expected[0]["rows"].items():
            live = case.first + r//4
            rare = int(case.rail<live)
            ordinary = 2012*(-8)*(live-rare)+rare
            want = rs(rs(16*ordinary*((1<<31)//(2047+2012*(live-rare)+rare)),23)*101,15)
            assert pv[0] == (288*(live-rare)+rare,-256*(live-rare),0,0)
            assert truth[(r//4*32+r%4)*128] == (min(127,max(-127,want))&255)
            assert m0 == 2047 and inv == (1<<31)//(2047+2012*(live-rare)+rare)
        assert all(x["rows"][case.width*4-1][3][0][0]==4_709_089 for x in expected)
    if case.sweep:
        assert all({x for pattern in case.patterns[h] for _,x in pattern}|{0} == set(range(-128,128))
                   for h in range(HEADS))
        assert all({key_at(case.cache[(j*8+h)*160:(j*8+h+1)*160],0) for j in range(case.n)}
                   == set(range(-32,32)) for h in range(HEADS))
    if case.name=="odd-nonperiodic":
        assert all(len(set(head["rows"][0][1][:case.first]))>=5 for head in expected)
        assert 0<clips<len(truth)//4
    return truth,clips,expected


def verify_scalar(case, truth):
    # Independent causal traversal checks the prefix reuse and peak grouping
    # in the bulk reference without materializing any intermediate planes.
    t = case.width//2
    head = 7
    r = 4*t+1
    q = case.patterns[head][r]
    p = case.first+t
    records = [case.cache[(j*8+head)*160:(j*8+head+1)*160] for j in range(p)]
    scores = [sum(x*key_at(rec,d) for d,x in q) for rec in records]
    bos_dot = sum(x*case.k0[head][d] for d,x in q)
    bos_score = (bos_dot+8)>>4
    peak = max(bos_score,max(scores))
    def lookup(s):
        upper = ((peak-s)*case.gain)>>32
        return case.table[min(768,(upper+1)>>1)]
    bos_mass = lookup(bos_score)
    masses = list(map(lookup,scores))
    inverse = (1<<31)//(bos_mass+sum(masses))
    for d in (0,1,63,127):
        total = 16*sum(w*value_at(rec,d) for w,rec in zip(masses,records,strict=True))
        total += bos_mass*case.v0[head][d]
        scaled = ((total*inverse+(1<<22))>>23)*101
        y = (scaled+(1<<14))>>15
        assert truth[(t*32+4*head+1)*128+d]==(max(-127,min(127,y))&255)


def information(case, truth, clips):
    return dict(case=case.name,n=case.n,width=case.width,first=case.first,capacity=case.capacity,
                clips=clips,sha256=sha256(truth).hexdigest(),cache_sha256=sha256(case.cache).hexdigest())


def device_check(torch, attn525, case, wanted, mode):
    truth, clips, expected = wanted
    def cuda(buf, dtype):
        return torch.frombuffer(buf,dtype=dtype).to("cuda")

    rec = cuda(case.cache,torch.uint8).view(1,case.capacity,8,160)
    q = cuda(operands(case),torch.int8).view(case.width,4096)
    k0 = cuda(array("h",chain.from_iterable(case.k0)),torch.int16).view(1,8,128)
    v0 = cuda(array("h",chain.from_iterable(case.v0)),torch.int16).view_as(k0)
    expected_out = cuda(truth,torch.int8).view_as(q)
    out = expected_out.bitwise_not()
    audit = torch.zeros(257,dtype=torch.int64,device="cuda")
    gain = torch.full((32,),case.gain if case.gain<1<<31 else case.gain-(1<<32),
                      dtype=torch.int32,device="cuda")
    table = torch.tensor(case.table,dtype=torch.int32,device="cuda")
    mo = torch.full_like(gain,101)
    so = torch.full_like(gain,15)
    pos = torch.arange(case.first,case.n+1,dtype=torch.int32,device="cuda")
    observed = set()

    def check(stage, **p):
        head = p["head"]
        identity = stage,head
        assert identity not in observed
        assert (p["batch"],p["offset"],p["count"],p["n"],p["rows"]) == (0,0,case.width,case.n,4*case.width)
        targets = expected[head]
        if stage=="qk":
            assert not int(p["scores"][:p["rows"],case.n:].count_nonzero()),(identity,"padded keys")
            assert not int(p["scores"][p["rows"]:].count_nonzero()),(identity,"padded queries")
        if stage=="pv":
            assert not int(p["products"][2*p["rows"]:].count_nonzero()),(identity,"padded mass rows")
        if stage=="qk" and case.sweep:
            # Match all 256 Q byte codes against every K6 code, for each head.
            dense = cuda(array("i",chain.from_iterable(targets["scores"])),torch.int32)
            assert torch.equal(p["scores"][:p["rows"],:case.n],dense.view(p["rows"],case.n).float()), identity
        for r,(scores,masses,bos,pv) in targets["rows"].items():
            if stage=="qk" and not case.sweep:
                assert p["scores"][r,:case.n].tolist()==scores,(identity,r,"QK")
            if stage=="mass":
                assert p["masses"][r,:case.n].tolist()==masses,(identity,r,"mass")
                assert p["bos"][r].tolist()==list(bos),(identity,r,"BOS")
            if stage=="pv":
                assert p["value_sum"] is None and (p["start"],p["length"]) == (0,case.n)
                a,b = p["products"][r].tolist(),p["products"][p["rows"]+r].tolist()
                actual = [(a[d],b[d],a[d+128],b[d+128]) for d in COLS]
                assert actual==pv,(identity,r,"PV",actual,pv)
        observed.add(identity)

    for diagnostic in (True,False):
        out.copy_(expected_out.bitwise_not())
        audit.zero_()
        attn525.prefill525(rec,q,k0,v0,gain,table,mo,so,out,audit,pos,case.first,case.width,
                          mode=mode,check=check if diagnostic else None)
        if not torch.equal(out, expected_out):
            i = tuple((out!=expected_out).nonzero()[0].tolist())
            raise ArithmeticError((case.name,diagnostic,i,int(out[i]),int(expected_out[i])))
        assert int(audit[-1])==0 and int(audit[:-1].sum())==clips,(case.name,diagnostic)
    assert observed=={(stage,h) for stage in ("qk","mass","pv") for h in range(HEADS)}
    assert torch.equal(rec.flatten(),cuda(case.cache,torch.uint8)),case.name
    return len(observed)


def run(options):
    if options.cpu:
        for case in fixtures():
            truth,clips,_ = reference(case)
            verify_scalar(case,truth)
            print(json.dumps(information(case,truth,clips)),flush=True)
        return
    out = options.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    import torch

    location = HERE.parent/"src/fp4/kernel"
    sys.path.insert(0,str(location))
    import attn525

    assert Path(attn525.__file__).resolve()==location/"attn525.py"
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability() in ((10,3),(10,0))
    os.environ["ATTN525_DIR"] = str(out)
    binary = attn525.library().binary
    receipt = out/"edge.jsonl"
    with receipt.open("x") as f:
        for case in fixtures():
            wanted = reference(case)
            row = information(case,*wanted[:2])
            try:
                checks = device_check(torch,attn525,case,wanted,options.mode)
            except Exception as error:
                print(json.dumps(dict(row,mode=options.mode,passed=False,error=repr(error))),file=f,flush=True)
                raise
            record = dict(row,mode=options.mode,checked_callbacks=checks,
                          source_sha256=sha256(Path(attn525.__file__).read_bytes()).hexdigest(),
                          binary_sha256=sha256(binary.read_bytes()).hexdigest(),
                          instruction_coverage="UNVERIFIED",passed=True)
            print(json.dumps(record),file=f,flush=True)
            print(json.dumps(record),flush=True)
    (out/"passed").touch()


if __name__=="__main__":
    if not __debug__ or sys.byteorder!="little" or array("h").itemsize!=2 or array("i").itemsize!=4:
        raise RuntimeError("requires a little-endian machine and assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,nargs="?")
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--mode",choices=("eightt","eightt-batch","eightt-retain"),default="eightt")
    args = parser.parse_args()
    if not args.cpu and args.out is None:
        parser.error("provide a fresh output path")
    run(args)
