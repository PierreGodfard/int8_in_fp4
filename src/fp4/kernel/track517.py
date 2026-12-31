"""Log first use of Triton kernels from staged candidates, outside CUDA graphs."""
from hashlib import sha256
import json
import re
import sys

SEEN={}


def capture(role,kernel):
    if kernel is None:
        return
    key=(role,id(kernel))
    if key in SEEN:
        return
    ptx=kernel.asm["ptx"]
    asm=re.sub(r"//[^\n]*|/\*.*?\*/","",ptx,flags=re.S)
    ops=[" ".join(v.split()) for v in re.findall(
        r"\b(?:tcgen05\.mma|wgmma\.mma|wmma\.mma|mma\.)[^;]+",asm)]
    if role=="pack":
        valid=not ops
    elif role=="fp8":
        valid=ops and all(".e4m3.e4m3." in op or "kind::f8f6f4" in op for op in ops)
    elif role=="fp4":
        valid=ops and all("tcgen05.mma" in op and "kind::mxf4nvf4" in op for op in ops)
    else:
        raise ValueError(role)
    if not valid:
        raise RuntimeError(("unexpected generated tensor instruction",role,ops[:4]))
    row=dict(role=role,ptx=sha256(ptx.encode()).hexdigest(),
             cubin=sha256(kernel.asm["cubin"]).hexdigest(),instructions=sorted(set(s.split()[0] for s in ops)),
             device_audit="UNVERIFIED")
    print("517 Triton "+json.dumps(row,sort_keys=True),file=sys.stderr,flush=True)
    SEEN[key]=(kernel,row)


def fp4(kernel):
    capture("fp4",kernel)


def snapshot():
    return [r for _,r in SEEN.values()]
