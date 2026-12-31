"""Signed int8 Walsh head. All data-dependent rounding is on dyadic or integer inputs."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _walsh(x, j, WIDTH:tl.constexpr):
    for p in tl.static_range(7):
        other=tl.gather(x, j^(1<<p),0)
        x=tl.where((j&(1<<p))==0,x+other,other-x)
    return x


@triton.jit
def _words_to_plane(X, XE, C, CE, K:tl.constexpr, WIDTH:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,WIDTH)
    w=tl.load(X+row*K+j,j<K,other=0).to(tl.float64)
    ex=tl.load(XE+j,j<K,other=0)
    y=_walsh(w*libdevice.exp2(ex.to(tl.float64)),j,WIDTH)
    peak=tl.max(tl.abs(y),0)
    # Binary64 exponent of peak, including exact threshold 127*2^e.
    bits=peak.to(tl.uint64,bitcast=True)
    e=((bits>>52)&2047).to(tl.int32)-1023-6
    e=tl.where(peak==0,0,e)
    e+= (peak>127.*libdevice.exp2(e.to(tl.float64))).to(tl.int32)
    code=libdevice.rint(y*libdevice.exp2((-e).to(tl.float64)))
    tl.store(C+row*K+j,code.to(tl.int8),j<K)
    tl.store(CE+row,e)


@triton.jit
def _logit_store(Z, AE, WE, OUT, V:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    z=tl.load(Z+row*V+col,col<V,other=0)
    e=tl.load(AE+row)+tl.load(WE+col,col<V,other=0)+16
    word=libdevice.rint(z.to(tl.float64)*libdevice.exp2(e.to(tl.float64))).to(tl.int64)
    tl.store(OUT+row*V+col,word,col<V)


def encode_words(x,xe):
    m,k=x.shape
    c=torch.empty_like(x,dtype=torch.int8);e=torch.empty(m,device=x.device,dtype=torch.int32)
    _words_to_plane[(m,)](x.contiguous(),xe,c,e,k,triton.next_power_of_2(k),num_warps=8)
    return c,e


_lt_engine=None
_lt_choices={}

def enable_lt(records):
    import json
    from lt201 import Engine
    global _lt_engine,_lt_choices
    _lt_engine=Engine()
    _lt_choices={(r['m'],r['k'],r['n']):r['chosen'] for r in records if r['chosen'] is not None}
    # Create descriptors eagerly before a graph may capture a serving stream.
    for shape,idx in _lt_choices.items():
        assert _lt_engine.plan(shape)[1]>idx

_row_plans = {}

def load_shape_plans(path):
    import json
    _row_plans.clear()
    if path.exists():
        for row in json.loads(path.read_text()):
            m,k,n,padded,idx=row
            if idx is not None:
                if _lt_engine.plan((padded,k,n))[1]<=idx:
                    raise ValueError("plan unavailable on this device")
                _row_plans[m,k,n]=padded,idx

def plane_mm(a,w):
    entry=_row_plans.get((len(a),a.shape[1],len(w)))
    if entry is not None:
        padded,idx=entry
        inp=torch.nn.functional.pad(a,(0,0,0,padded-len(a))) if padded!=len(a) else a
        return _lt_engine.run(inp,w,idx)[:len(a)]
    m=a.shape[0]
    choice=_lt_choices.get((m,a.shape[1],w.shape[0]))
    if choice is not None:
        return _lt_engine.run(a,w,choice)
    if m%8 or m<32:
        n=max(32,triton.cdiv(m,8)*8)
        return torch._int_mm(torch.nn.functional.pad(a,(0,0,0,n-m)),w.T)[:m]
    return torch._int_mm(a,w.T)


def setup_transform(w,divide=128):
    # Offline conversion, one immutable exponent per output channel.
    n,k=w.shape
    encoded=torch.empty((n,k),device="cuda",dtype=torch.int8)
    es=torch.empty(n,device="cuda",dtype=torch.int32)
    for begin in range(0,n,256):
        x=w[begin:begin+256].to(device="cuda",dtype=torch.float64)
        shape=x.shape
        for p in range(7):
            v=x.reshape(-1,2,1<<p)
            x=torch.stack((v[:,0]+v[:,1],v[:,0]-v[:,1]),1)
        x=x.reshape(shape)/divide
        peak=x.abs().amax(1,keepdim=True);mant,e=torch.frexp(peak)
        e=torch.where(peak==0,0,e-7+(mant>127/128).int())
        encoded[begin:begin+len(x)]=torch.round(torch.ldexp(x,-e)).to(torch.int8)
        es[begin:begin+len(x)]=e[:,0]
    return encoded,es


def logits(words,xe,w,we):
    a,e=encode_words(words,xe)
    z=plane_mm(a,w)
    out=torch.empty_like(z,dtype=torch.int64)
    _logit_store[(z.shape[0],triton.cdiv(z.shape[1],256))](z,e,we,out,z.shape[1],256,num_warps=4)
    return out
