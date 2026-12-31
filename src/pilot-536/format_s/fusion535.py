"""One-device fused chain and fixed plan restoration."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import subprocess

import torch
import fast508 as fast
import protocol508 as p
from protocol508 import check

P,I,L = C.c_void_p,C.c_int,C.c_longlong
W = 14336
_lib = None


def build(folder,kernel,stores):
    global _lib
    src,target = folder/"fusion.cu",folder/"fusion.so"
    src = stores/"fusion535.cu"
    check(p.sha(src) == "31fa06120d8e92930a8b5dbe815d9257ddfc51707a18c42902e51633b3dac424", "fusion CUDA source")
    arch = "sm_"+"".join(map(str,torch.cuda.get_device_capability()))
    command = ["nvcc","-std=c++17","-O3","-arch="+arch,"-shared","-Xcompiler","-fPIC",
               "-I",str(stores),str(src),"-o",str(target),"-lcublasLt"]
    subprocess.run(command,check=True)
    lib = C.CDLL(str(target))
    lib.run508.argtypes = fast._lib.run508.argtypes
    lib.create508.argtypes = fast._lib.create508.argtypes
    gu = [P,P,P,L,L,P,P,L,I,P,I,P,P]
    norm = [P,P,P,L,I,P,P,I,P,P]
    lib.s_gate_mulhi.argtypes = gu
    lib.s_gate_fused.argtypes = gu+[P,P,P,P,I]
    lib.s_gate_packed.argtypes = gu+[P,P,P,P,I]
    lib.s_norm_high.argtypes = norm
    lib.s_norm_fused.argtypes = norm+[P,P]
    _lib = lib
    return command


def stream():
    return torch.cuda.current_stream().cuda_stream


def pointer(x):
    return None if x is None else x.data_ptr()


def restore(config,sx,sw):
    meta = fast.Meta()
    blob = bytes.fromhex(config["blob"])
    check(0<len(blob)<=128,"serialized plan bytes")
    meta.attr[:] = [config[k] for k in p.ATTR]+[len(blob)]
    meta.blob[:len(blob)] = blob
    handle,n = P(),I()
    actual = (fast.Meta*4)()
    rc = _lib.create508(config["m"],config["k"],config["n"],sx,sw,actual,C.byref(n),C.byref(handle),
                        C.byref(meta))
    check(rc==0 and n.value==1 and bytes(actual[0])==bytes(meta),"algorithm restore")
    return handle


@lru_cache(None)
def plans(m,k,n):
    check(not torch.cuda.is_current_stream_capturing(),"warm descriptors before capture")
    route = fast._active[m,k,n]
    check(route["mode"]=="six" and len(route["plans"])==2,"expected six")
    mp,kp,np = p.geometry("six",m,k,n)
    check((kp,np)==(k,n) and (k,n) in ((4096,28672),(14336,4096)),"projection shape")
    sx = fast.base.scales(mp,k,0)
    sw = fast.base.scales(n,k,1)
    descriptors = []
    for h,record in enumerate(route["plans"]):
        check((record["m"],record["k"],record["n"])==(mp,3*k,n),"physical plan dimensions")
        descriptors.append(restore(record,sx[h].data_ptr(),sw[h].data_ptr()))
    return tuple(descriptors)


def partials(m,x,w,packed=None):
    weight,sw,n,k = w
    first,second = plans(m,k,n)
    mp = (m+31)//32*32
    check(sw is fast.base.scales(n,k,1),"weight scales")
    if packed is None:
        check(x.shape==(m,k) and x.dtype==torch.int8 and x.is_contiguous(),"activation")
        packed = torch.empty((2,mp,3*k//2),dtype=torch.uint8,device="cuda")
    else:
        check(x is None and packed.shape==(2,mp,3*k//2) and packed.dtype==torch.uint8,"packed activation")
    tmp = torch.empty((2,mp,n),dtype=torch.float32,device="cuda")
    rc = _lib.run508(pointer(x),pointer(fast._lut),pointer(packed),pointer(weight),pointer(tmp),None,
                     pointer(fast._work),first,second,m,k,n,mp,k,n,0,stream())
    check(rc==0,("partial projection",rc))
    return tmp


def projected(method,z,m,n,inspect):
    if method=="base":
        check(z.shape==(m,n) and z.dtype==torch.int32,"unfused input")
        return z,None,z if inspect else None
    check(z.shape==(2,(m+31)//32*32,n) and z.is_contiguous() and z.dtype==torch.float32,"FP32 partials")
    audit = torch.empty((m,n),dtype=torch.int32,device="cuda") if inspect else None
    return z[0],z[1],audit


def gate(method,m,z,t,counters,inspect):
    mp = (m+31)//32*32
    first,second,audit = projected(method,z,m,2*W,inspect)
    d = torch.empty((m,W),dtype=torch.int8,device="cuda") if inspect or method!="packed" else None
    packed = torch.empty((2,mp,3*W//2),dtype=torch.uint8,device="cuda") if method=="packed" else None
    args = (pointer(first),pointer(t.sg),pointer(t.su),t.mg,t.mu,pointer(t.silu),pointer(t.sign),t.pm,t.ps,
            pointer(d),m,pointer(counters[0]),stream())
    if method=="base":
        rc = _lib.s_gate_mulhi(*args)
    else:
        fn = _lib.s_gate_packed if method=="packed" else _lib.s_gate_fused
        rc = fn(*args,pointer(second),pointer(audit),pointer(packed),pointer(fast._lut),mp)
    check(rc==0,("gate store",rc))
    return d,packed,audit


def norm(method,skip,z,t,counters,inspect):
    m = skip.size(0)
    first,second,audit = projected(method,z,m,4096,inspect)
    r = torch.empty_like(skip)
    a = torch.empty((m,4096),dtype=torch.int8,device="cuda")
    args = (pointer(skip),pointer(first),pointer(t.sd),t.md,t.eps,pointer(r),pointer(a),m,
            pointer(counters[1]),stream())
    if method=="base":
        rc = _lib.s_norm_high(*args)
    else:
        rc = _lib.s_norm_fused(*args,pointer(second),pointer(audit))
    check(rc==0,("norm store",rc))
    return r,a,audit


# Appended to the verified work-508 fusion bindings during staging.
import sys
import tempfile
from types import SimpleNamespace


def setup(model):
    check(torch.cuda.get_device_capability() == (10,3), '535 targets one B300')
    check(0 < model.config['epsilon'] < 2**31, 'positive norm epsilon')
    silu, sign = model.tab['silu'], model.down_signs
    check(silu.dtype == torch.int32 and silu.numel() == 4096 and
          silu.long().abs().max().item() <= 131068, 'enrolled SiLU')
    check(sign.dtype == torch.int8 and sign.numel() == W and
          torch.all(sign.abs() == 1).item(), 'down signs')
    if _lib is None:
        stores = Path(__file__).resolve().parent
        folder = Path(tempfile.mkdtemp(prefix='mlp535-'))
        command = build(folder,stores.parent/'kernel',stores)
        print('535 fusion', command, p.sha(folder/'fusion.so'), file=sys.stderr, flush=True)


def eligible(length, rows, registry):
    if length <= 0 or rows < 512:
        return False
    # An absent plan must still fail closed, as in the release.
    return all(registry[rows,k,n]['mode'] == 'six'
               for k,n in ((4096,28672),(14336,4096)))


def mlp(model, layer, x, mid, put, weights):
    def weight(w):
        original, pack = weights[w.data_ptr()]
        check(w is original, 'unbound MLP weight')
        return pack

    m = x.size(0)
    t = SimpleNamespace(sg=layer.gate_gain, su=layer.up_gain, sd=layer.dgain,
                        mg=layer.m['gate'], mu=layer.m['up'], md=layer.m['down'],
                        silu=model.tab['silu'], sign=model.down_signs, pm=layer.pm,
                        ps=layer.ps, eps=model.config['epsilon'])
    counters = model.counters[4:6]
    gu = partials(m,x,weight(layer.gu))
    d,_,_ = gate('fused',m,gu,t,counters,False)
    del gu
    put('down_input',d)
    model.mark('down')
    down = partials(m,d,weight(layer.down))
    r,a,_ = norm('fused',mid,down,t,counters,False)
    put('output',r)
    model.mark('other')
    return r,a
