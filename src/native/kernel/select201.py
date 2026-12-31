"""Same K1 words and lowest-ID argmax as the full logits, with a two-level reduction."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from head201 import encode_words,plane_mm

@triton.jit
def _best(Z,AE,WE,BV,BI,V:tl.constexpr,B:tl.constexpr,NB:tl.constexpr):
    row=tl.program_id(0);tile=tl.program_id(1);j=tile*B+tl.arange(0,B)
    z=tl.load(Z+row*V+j,j<V,other=0)
    e=tl.load(AE+row)+tl.load(WE+j,j<V,other=0)+16
    word=libdevice.rint(z.to(tl.float64)*libdevice.exp2(e.to(tl.float64))).to(tl.int64)
    word=tl.where(j<V,word,-(1<<62))
    peak=tl.max(word,0)
    first=tl.min(tl.where((word==peak)&(j<V),j,V),0)
    tl.store(BV+row*NB+tile,peak);tl.store(BI+row*NB+tile,first)

@triton.jit
def _winner(BV,BI,O,NB:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,B)
    v=tl.load(BV+row*NB+j,j<NB,other=-(1<<62))
    i=tl.load(BI+row*NB+j,j<NB,other=2147483647)
    high=tl.max(v,0)
    tl.store(O+row,tl.min(tl.where(v==high,i,2147483647),0))

def from_dot(z,ae,we):
    m,v=z.shape;b=512;nb=triton.cdiv(v,b)
    bv=torch.empty((m,nb),device=z.device,dtype=torch.int64);bi=torch.empty_like(bv,dtype=torch.int32)
    out=torch.empty(m,device=z.device,dtype=torch.int64)
    _best[(m,nb)](z,ae,we,bv,bi,v,b,nb)
    _winner[(m,)](bv,bi,out,nb,triton.next_power_of_2(nb))
    return out

def next_ids(m,x):
    hf=m.norm(x.contiguous(),m.gf,m.xf)
    a,ae=encode_words(hf,m.xf)
    return from_dot(plane_mm(a,m.wh),ae,m.we)
