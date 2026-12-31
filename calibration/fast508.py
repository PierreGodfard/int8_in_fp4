"""One-device runtime for exact calibrated FP4 linear products."""
import ctypes as C
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
import torch
import fp4504 as base
import protocol508 as proto
from protocol508 import check, sha, compact

HERE = Path(__file__).resolve().parent
P,I = C.c_void_p,C.c_int
_lib = _lut = _work = _active = None
_logged = set()


class Meta(C.Structure):
    _fields_ = [("attr", C.c_uint64*11), ("blob", C.c_ubyte*128)]


def libraries():
    files,versions = {},{}
    for line in Path("/proc/self/maps").read_text().splitlines():
        info = line.split(None,5)
        if len(info)!=6:
            continue
        path = Path(info[5])
        if not path.name.lower().startswith("libcublas") or str(path) in files:
            continue
        files[str(path)] = sha(path)
        if "cublasLt" in path.name:
            version = C.CDLL(str(path)).cublasLtGetVersion
            version.restype = C.c_size_t
            versions[str(path)] = version()
    check(len(versions)==1,("mapped cuBLASLt libraries",versions))
    return dict(files=files,cublaslt_versions=versions,error=None)


def _open(path):
    global _lib,_lut,_work
    check(_lib is None, "already initialized")
    check(torch.cuda.get_device_capability() in ((10,0),(10,3)), "expected Blackwell")
    check(torch.cuda.device_count()==1 and not torch.cuda.is_current_stream_capturing(), "single GPU warmup")
    old,_,_work = base.setup()
    lib = C.CDLL(str(path))
    lib.create508.argtypes = [I]*3+[P]*6
    lib.run508.argtypes = [P]*9+[I]*7+[P]
    _lib = lib
    planes = base.digits.planes()
    codes = [proto.lut_entry(base.digits.encode(planes[t if t<128 else t-256])) for t in range(256)]
    check(codes[0]==0,"canonical padding")
    _lut = torch.tensor(codes,device="cuda",dtype=torch.int32)
    query = subprocess.check_output(["nvidia-smi","--query-gpu=uuid,driver_version","--format=csv,noheader"],
                                    text=True).strip()
    uuid,driver = [s.strip() for s in query.split(",")]
    check(uuid.startswith("GPU-"),uuid)
    return dict(uuid=uuid,name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                driver=driver,torch=str(torch.__version__),cuda=torch.version.cuda,libraries=libraries(),
                fast_sha=sha(path),base_sha=sha(Path(old._name)))


def build(folder):
    arch = "sm_"+"".join(map(str,torch.cuda.get_device_capability()))
    path = folder/"fast508.so"
    check(not path.exists(),"refuse existing binary")
    command = ["nvcc","-std=c++17","-O3","-arch="+arch,"-shared","-Xcompiler","-fPIC",
               str(HERE/"fast508.cu"),"-o",str(path),"-lcublasLt"]
    subprocess.run(command,check=True)
    return _open(path),command


def configure(folder):
    """Bind plans and binary from the completed calibration on this device."""
    global _active
    directory = Path(folder).resolve(strict=True)
    digest = sha(directory/"plans.json")
    check((directory/"finished").read_text().strip()==digest,"incomplete plan manifest")
    saved = json.loads((directory/"plans.json").read_text())
    for mod in (base,base.digits,proto):
        check(Path(mod.__file__).resolve()==HERE/(mod.__name__+".py"),"runtime dependency path")
    for p in proto.RUNTIME:
        check(sha(HERE/p)==saved["sources"][p],("runtime source",p))
    binary = directory/"fast508.so"
    check(sha(binary)==saved["identity"]["fast_sha"],"fast508 binary")
    identity = _open(binary)
    check(identity==saved["identity"],("runtime mismatch",identity,saved["identity"]))
    versions = identity["libraries"]["cublaslt_versions"].values()
    rows = {}
    for r in saved["rows"]:
        proto.validate_row(r,versions)
        shape = tuple(r["shape"])
        check(shape not in rows,("duplicate",shape))
        rows[shape] = r
    check(proto.digest(list(rows))==proto.SHAPES_SHA,"incomplete or reordered plan manifest")
    _active = rows
    print("508 loaded "+compact(dict(identity=identity,sha=digest)),file=sys.stderr,flush=True)


@lru_cache(None)
def _uniform(rows,k):
    check(not torch.cuda.is_current_stream_capturing(),"warm scales first")
    out = torch.full(((rows+127)//128,k//64,32,4,4),base.digits.scale_code(2),
                     device="cuda",dtype=torch.uint8)
    if rows%128:
        out[-1,:,:,(rows%128)//32:,:].zero_()
    return out


def _scales(mode,mp,kp,np):
    if mode=="reuse":
        return _uniform(mp,kp),_uniform(np,kp)
    return base.scales(mp,kp,0),base.scales(np,kp,1)


def _plan(m,k,n,sx,sw,restore):
    meta = (Meta*4)()
    count = I()
    handle = P()
    saved = None
    if restore is not None:
        saved = Meta()
        blob = bytes.fromhex(restore["blob"])
        check(0<len(blob)<=128,"algorithm bytes")
        saved.attr[:] = [restore[key] for key in proto.ATTR]+[len(blob)]
        saved.blob[:len(blob)] = blob
    rc = _lib.create508(m,k,n,sx,sw,meta,C.byref(count),C.byref(handle),
                        None if saved is None else C.byref(saved))
    check(rc==0 and 0<count.value<=4,("create508",rc,m,k,n))
    choices = []
    for item in meta[:count.value]:
        attrs = dict(zip(proto.ATTR,item.attr[:10],strict=True))
        choices.append(dict(m=m,k=k,n=n,**attrs,blob=bytes(item.blob[:item.attr[10]]).hex()))
    if restore is not None:
        check(choices==[restore],("plan restoration",choices,restore))
    return handle,choices


@lru_cache(None)
def _catalog(mode,mp,kp,np,restore):
    check(_lib is not None and not torch.cuda.is_current_stream_capturing(),"warm plans first")
    sx,sw = _scales(mode,mp,kp,np)
    calls = 1 if mode=="reuse" else 2
    width = kp if calls==1 else 3*kp
    rows = [None]*calls if restore is None else json.loads(restore)
    check(len(rows)==calls,"wrong plan count")
    halves = [_plan(mp,width,np,sx.data_ptr()+h*(sx.numel()//calls),
                    sw.data_ptr()+h*(sw.numel()//calls),rows[h]) for h in range(calls)]
    options = [list(z) for z in zip(*(s for _,s in halves))]
    return halves[0][0],halves[1][0] if calls==2 else None,options


def candidates(mode,shape):
    return _catalog(mode,*proto.geometry(mode,*shape),None)[2]


def pack(w):
    return base.pack(w,1)


def first_half(weight):
    packed,_,_,k = weight
    return packed[0].view(3*packed.size(1),((k+63)//64)*32)


@lru_cache(None)
def _dispatch(shape):
    check(_active is not None,"call configure before serving")
    row = _active.get(shape)
    if row is None:
        return dict(shape=list(shape),mode="legacy",candidate=None,plans=[]),None
    return row,compact(row["plans"])


def plane_mm(x,weight,*,mode="auto",candidate=0,restore=None,return_partial=False):
    packed,sw,n,k = weight
    m = x.size(0)
    shape = (m,k,n)
    serving = mode=="auto"
    if serving:
        row,restore = _dispatch(shape)
        mode = row["mode"]
        candidate = 0
    if mode=="legacy":
        result = base.plane_mm(x,weight,return_partial=return_partial)
    else:
        mp,kp,np = proto.geometry(mode,*shape)
        check(x.is_cuda and x.device==packed.device and x.dtype==torch.int8 and x.is_contiguous()
              and x.ndim==2 and x.size(1)==k,"expected compatible signed contiguous matrices")
        check(packed.dtype==torch.uint8 and packed.is_contiguous() and
              packed.shape==(2,((n+31)//32)*32,3*kp//2) and sw is base.scales(packed.size(1),kp,1),
              "canonical six-plane pack required")
        first,second,choices = _catalog(mode,mp,kp,np,restore)
        check(0<=candidate<len(choices),"invalid candidate")
        reuse = mode=="reuse"
        w = first_half(weight) if reuse else packed
        a = torch.empty((mp,kp//2 if reuse else 3*kp),device=x.device,dtype=torch.uint8)
        tmp = torch.empty((1 if reuse else 2,mp,np),device=x.device,dtype=torch.float32)
        out = torch.empty((m,n),device=x.device,dtype=torch.int32)
        rc = _lib.run508(x.data_ptr(),_lut.data_ptr(),a.data_ptr(),w.data_ptr(),tmp.data_ptr(),
                         out.data_ptr(),_work.data_ptr(),first,second,m,k,n,mp,kp,np,candidate,
                         torch.cuda.current_stream().cuda_stream)
        check(rc==0,("run508",rc,shape))
        if return_partial:
            parts = (tmp[0,:3*m,:3*n].view(3,m,n,3).permute(0,3,1,2) if reuse else tmp[:,:m,:n])
            result = out,parts
        else:
            result = out
    if serving and shape not in _logged:
        print("508 dispatch "+compact(dict(**row,calls=1 if mode=="reuse" else 2)),file=sys.stderr,flush=True)
        _logged.add(shape)
    return result
