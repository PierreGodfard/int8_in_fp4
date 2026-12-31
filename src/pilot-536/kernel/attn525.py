"""Eight-product FP4 attention with one host-to-C submission."""

from contextlib import nullcontext
import ctypes as C
from guard527 import Budget
budget527 = Budget()
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
MODES = {"eightt-batch": 0, "eightt": 3, "reuse528": 4, "mass528": 5, "base527": 1, "key528": 6, "eightt-retain": 2}
WINDOW = 512
WIDTH = 128
WORKSPACE = 32 << 20
ALIGNMENT = 256
LUT_BYTES = 770*8


def align(number, multiple):
    return (number+multiple-1)//multiple*multiple


class Window(C.Structure):
    _fields_ = [
        *((name,C.c_void_p) for name in ("qs","ks","ms","vs")),
        *((name,C.c_size_t) for name in ("bos","x","key","scores","mass","value","pv","debug")),
        *((name,C.c_int) for name in ("first","offset","count","n","mp","np","rp","kp")),
    ]


class Submission(C.Structure):
    _fields_ = [
        *((name,C.c_void_p) for name in ("rec","q","k0","v0","gain","table","mo","so","out","audit",
                                        "pos","arena","workspace")),
        ("workspace_bytes",C.c_size_t), ("extra528",C.c_size_t),
        ("windows",C.POINTER(Window)),
        *((name,C.c_int) for name in ("width","cap","windows_per_batch","batch_start","batches",
                                     "head_start","heads","window_start","window_count",
                                     "algorithm","allow_plan")),
    ]


def window_layout(first, offset, count, cap, debug):
    """Byte offsets in one scratch arena, sized for the largest window."""
    n = first-1+offset+count if first>0 else cap
    rows = 4*count
    # The transposed cuBLASLt TN call sees np as M. Guard CUB-9577 on B300.
    mp,np,rp,kp = align(rows,32),align(n,64),align(2*rows,32),align(n,64)
    bos = align(LUT_BYTES,ALIGNMENT)
    cursor = bos+align(rows*8,ALIGNMENT)
    sizes = dict(x=mp*384,key=np*384,scores=4*mp*np,mass=rp*kp,
                 value=2*WIDTH*kp,pv=4*rp*(2*WIDTH),debug=2*rows*n)
    if debug:
        offsets = {}
        for field, size in sizes.items():
            offsets[field] = cursor
            cursor += align(size,ALIGNMENT)
    else:
        # X and K are dead after QK. Score storage is dead after mass
        # formation. Keep mass disjoint from value and PV result.
        x = mass = cursor
        key = x+align(sizes["x"],ALIGNMENT)
        scores = value = max(key+align(sizes["key"],ALIGNMENT),mass+align(sizes["mass"],ALIGNMENT))
        pv = value+align(sizes["value"],ALIGNMENT)
        cursor = max(scores+align(sizes["scores"],ALIGNMENT),pv+align(sizes["pv"],ALIGNMENT))
        offsets = dict(x=x,key=key,scores=scores,mass=mass,value=value,pv=pv,debug=0)
    return Window(bos=bos,first=first,offset=offset,count=count,n=n,mp=mp,np=np,rp=rp,kp=kp,
                  **offsets),cursor


@lru_cache(None)
def library():
    import torch

    capability = torch.cuda.get_device_capability()
    if (torch.cuda.device_count()!=1 or capability not in ((10,0),(10,3))
            or torch.cuda.is_current_stream_capturing()):
        raise RuntimeError("Warm up before capture on exactly one B200/B300")
    if not all((HERE/name).is_file() for name in ("attn524.cu","audit.cuh","transpose524.cuh")):
        raise RuntimeError("Stage the SHA-pinned work 524 sources using stage525.py")
    arch = "sm_"+"".join(map(str,capability))
    parent = os.getenv("ATTN525_DIR",os.getenv("ATTN524_DIR"))
    root = Path(tempfile.mkdtemp(prefix="attn525-",dir=parent))
    target = root/"attn525.so"
    subprocess.run(["nvcc","-std=c++17","-O3","-arch="+arch,"-shared","-Xcompiler","-fPIC",
                    str(HERE/"attn525.cu"),"-o",str(target),"-lcublasLt"],check=True)
    print("ATTN525",target,sha256(target.read_bytes()).hexdigest(),file=sys.stderr,flush=True)
    lib = C.CDLL(str(target))
    lib.binary = target
    ptr, integer = C.c_void_p, C.c_int
    for name, expected in (("a525_window_size",C.sizeof(Window)),("a525_call_size",C.sizeof(Submission))):
        fn = getattr(lib,name)
        fn.argtypes,fn.restype = [],C.c_size_t
        if fn()!=expected:
            raise RuntimeError(f"{name}: Python/C size mismatch")
    lib.a524_scales.argtypes = [ptr,integer,integer,integer,ptr]
    lib.a524_scales.restype = integer
    lib.a525_run.argtypes = [C.POINTER(Submission),ptr]
    lib.a525_run.restype = integer
    lib.a525_prepare.argtypes = [integer]
    lib.a525_prepare.restype = integer
    return lib


def require_status(operation, code):
    if code == -524:
        raise RuntimeError(f"{operation} has no eligible FP4 vendor plan. See the logged shape.")
    if code == -525:
        raise RuntimeError(f"{operation} needs the exact geometry warmed before graph capture")
    if code:
        raise RuntimeError(f"{operation} failed with status {code}")


@lru_cache(None)
def prepare(algorithm):
    import torch

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the chosen attention algorithm before graph capture")
    require_status("dynamic shared-memory configuration",library().a525_prepare(algorithm))


@lru_cache(None)
def workspace(device):
    import torch

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the vendor workspace before graph capture")
    return torch.empty(WORKSPACE,dtype=torch.uint8,device=device)


@lru_cache(None)
def scale(device, rows, kp, scheme):
    import torch

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up all scale shapes before graph capture")
    planes = 6 if scheme<2 else 2
    size = align(rows,128)*kp*planes//16
    budget527.reserve_scale(size)
    values = torch.empty(size,dtype=torch.uint8,device=device)
    require_status("scale preparation",library().a524_scales(
        values.data_ptr(),rows,kp,scheme,torch.cuda.current_stream().cuda_stream))
    return values


@lru_cache(maxsize=64)
def geometry(device, starts, width, cap, debug):
    layouts = []
    bytes_total = 0
    for first in starts:
        for offset in range(0,width,WINDOW):
            item,size = window_layout(first,offset,min(WINDOW,width-offset),cap,debug)
            item.qs = scale(device,item.mp,WIDTH,0).data_ptr()
            item.ks = scale(device,item.np,WIDTH,1).data_ptr()
            item.ms = scale(device,item.rp,item.kp,4).data_ptr()
            item.vs = scale(device,2*WIDTH,item.kp,5).data_ptr()
            budget527.reserve_plans(item)
            layouts.append(item)
            bytes_total = max(bytes_total,size)
    return (Window*len(layouts))(*layouts),bytes_total


def report_checks(torch, arena, layout, check, batch, head):
    def view(offset, dtype, itemsize, rows, cols):
        return arena.narrow(0,offset,rows*cols*itemsize).view(dtype).view(rows,cols)

    r = 4*layout.count
    coords = dict(batch=batch,head=head,offset=layout.offset,count=layout.count,n=layout.n,rows=r)
    check("qk",scores=view(layout.scores,torch.float32,4,layout.mp,layout.np),**coords)
    check("mass",masses=view(layout.debug,torch.int16,2,r,layout.n),
          bos=view(layout.bos,torch.int32,4,r,2),**coords)
    check("pv",products=view(layout.pv,torch.float32,4,layout.rp,2*WIDTH),
          value_sum=None,start=0,length=layout.n,**coords)


def prefill525(rec,q,k0,v0,gain,table,mo,so,out,audit,pos,first,width,*,mode="eightt",
               starts525=None,starts524=None,check=None,profile=False):
    """Work 524 ABI, including its eager qk/mass/pv debug events."""
    import torch

    b,cap,heads,record = rec.shape
    if (mode not in MODES or not 1<=b<=8 or not 1<=width<=cap<=16384 or heads!=8 or record!=160
            or (first!=-1 and not 1<=first<=cap-width+1)):
        raise ValueError("invalid K6/V4 prefill geometry or mode")
    if starts525 is not None and starts524 is not None:
        raise ValueError("specify only one starts argument")
    starts = starts524 if starts524 is not None else starts525
    if starts is None:
        starts = (first,)*b
    elif not (first==-1 and isinstance(starts,tuple) and len(starts)==b and
              all(type(s) is int and 1<=s<=cap-width+1 for s in starts)):
        raise ValueError("invalid absolute starts")
    capture = torch.cuda.is_current_stream_capturing()
    if capture and (check is not None or profile):
        raise ValueError("callbacks and NVTX require eager execution")
    device_id = torch.cuda.current_device()
    tensors = ((rec,torch.uint8,b*cap*8*160),(q,torch.int8,b*width*4096),
               (k0,torch.int16,b*8*128),(v0,torch.int16,b*8*128),
               (gain,torch.int32,32),(table,torch.int32,769),(mo,torch.int32,32),
               (so,torch.int32,32),(out,torch.int8,b*width*4096),
               (audit,torch.int64,257),(pos,torch.int32,b*width))
    for tensor,dtype,count in tensors:
        if (not tensor.is_cuda or tensor.device.index!=device_id or not tensor.is_contiguous()
                or tensor.dtype!=dtype or tensor.numel()!=count):
            raise ValueError((tensor.shape,tensor.dtype,dtype,count))
    algorithm = MODES[mode]
    prepare(algorithm)
    windows,size = geometry(q.device,starts,width,cap,check is not None)
    extra528 = align(size,ALIGNMENT)
    nw = (width+WINDOW-1)//WINDOW
    if (check is None and algorithm in (3,4,6) and 2<=nw<=4
            and any(s>0 and (algorithm==3 or (s-1)%64==0) for s in starts)):
        # Private scratch for one head reused serially across heads/batch.
        # K[align(cap,64),384], and at most nw * V[256,align(cap,64)].
        size = extra528 + align(cap,64)*(384+(0 if algorithm==6 else nw*256))
    else:
        extra528 = 0
    arena = torch.empty(size,dtype=torch.uint8,device=q.device) if check is None else None
    vendor = workspace(q.device)
    run = Submission(*(a.data_ptr() for a,_,_ in tensors),None if arena is None else arena.data_ptr(),vendor.data_ptr(),
                     vendor.numel(),extra528,windows,width,cap,nw,0,b,0,8,0,nw,algorithm,int(not capture))
    lib = library()
    stream = torch.cuda.current_stream().cuda_stream
    if check is None:
        with (torch.cuda.nvtx.range("attn525 prefill") if profile else nullcontext()):
            require_status("attention",lib.a525_run(C.byref(run),stream))
    else:
        run.batches = run.heads = run.window_count = 1
        for batch in range(b):
            run.batch_start = batch
            for head in range(8):
                run.head_start = head
                for w in range(nw):
                    run.window_start = w
                    layout = windows[batch*nw+w]
                    debug_size = layout.debug+align(8*layout.count*layout.n,ALIGNMENT)
                    arena = torch.empty(debug_size,dtype=torch.uint8,device=q.device)
                    run.arena = arena.data_ptr()
                    require_status("attention debug",lib.a525_run(C.byref(run),stream))
                    report_checks(torch,arena,layout,check,batch,head)


prefill524 = prefill525
