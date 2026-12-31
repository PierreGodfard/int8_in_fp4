"""Forward from the pinned W8 enrolment. Every GEMM reads signed byte weights."""
import hashlib
import os
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from guard527 import check_mass, check_layer
import fast508 as _fast
if Path(_fast.__file__).resolve() != Path(__file__).resolve().parents[1]/'kernel'/'fast508.py':
    raise RuntimeError('unexpected operator import')
_fast.configure(os.environ['PLANS517'])
_prepare504 = _fast.pack

def _call504(a,w):
    key = (a.size(0),w[3],w[2])
    if key not in _fast._active or _fast._active[key]['mode'] not in ('reuse','six'):
        raise ValueError(('no calibrated v3 plan', key))
    return _fast.plane_mm(a,w)

_packed504={}
def _bind504(weight):
    if weight.data_ptr() in _packed504:raise RuntimeError('duplicate weight')
    _packed504[weight.data_ptr()]=(weight,_prepare504(weight))

def plane_mm(a,w):
    key=w.data_ptr()
    original,packed=_packed504[key]
    if w is not original:raise RuntimeError("unexpected weight")
    return _call504(a,packed)

from .kernels import Kernels, head_store
from . import fusion535 as fused

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "2d54cffb707d13960b41391b4e720f222d525ec98be8236839765f03ae0f8145"
SITES = ("QKV","prefill_attention","decode_attention","O","gate_up","down","other")


def to_gpu(x,dtype=None):
    return torch.as_tensor(np.asarray(x),device="cuda",dtype=dtype)


def read_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def verify_bundle(root,files=None):
    manifest=(root/"manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest()!=MANIFEST:
        raise ValueError("unexpected integer manifest")
    for name,want in json.loads(manifest).items():
        if files is not None and name not in files: continue
        with (root/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=want:
                raise ValueError("tensor hash mismatch "+name)


def rounded_gain(multiplier,shift):
    """Positive signed gain for exact floor-with-bias using signed multiply-high."""
    s=np.asarray(shift,dtype=np.int64)
    if np.any(s<2) or np.any(s>33):
        raise ValueError("shift outside signed multiply-high domain")
    gain=np.asarray(multiplier,dtype=np.int64)<<(33-s)
    if gain.min()<1 or gain.max()>np.iinfo(np.int32).max:
        raise ValueError("multiplier outside signed multiply-high domain")
    return to_gpu(gain.astype(np.int32))


def rounded(x,k):
    """Integer B for the canonical wide stores, including signed input refinements."""
    if isinstance(k,int):
        return ((x+(1<<(k-1)))>>k) if k>0 else x<<(-k)
    right=k.clamp_min(0).long()
    return ((x>>right)+(((x>>(right-1).clamp_min(0))&1)*(k>0))) << (-k).clamp_min(0)


def hadamard(x,sign):
    shape=x.shape
    y=x.reshape(-1,sign.numel())*sign
    span=1
    while span<sign.numel():
        pair=y.reshape(-1,2,span)
        left,right=pair.unbind(1)
        y=torch.stack((left+right,left-right),dim=1)
        span*=2
    return y.reshape(shape)


def wide_mm(a,w):
    """Euclidean base-128 planes. The third is signed, including on the int16 rails."""
    x=a.int()
    digits=torch.cat(((x&127).to(torch.int8),((x>>7)&127).to(torch.int8),(x>>14).to(torch.int8)))
    lo,mi,hi=plane_mm(digits,w).chunk(3)
    return lo.long()+(mi.long()<<7)+(hi.long()<<14)


class Model:
    def __init__(self,root,bits=6,*,layers=None,ends=True):
        self.root=Path(root)
        if bits not in (5,6):
            raise ValueError("unsupported key width")
        subset=None
        if layers is not None:
            names=("q","k","v","o","gate","up","down")
            subset={"config.json","shared.npz"}
            for i in layers:
                stem=f"L{i:02d}."
                subset.update(stem+n+".npy" for n in names)
                subset.update((stem+"params.npz",stem+f"k{bits}.npz"))
            if ends: subset.update(("embedding.npy","head.npy","head.npz"))
        verify_bundle(self.root,subset)
        self.bits=bits
        self.config=json.loads((self.root/"config.json").read_text())
        shared=read_npz(self.root/"shared.npz")
        if bits != 6:
            raise ValueError("527 requires the frozen K6/V4 layout")
        check_mass(shared["mass"])
        # Bound the signed H128 at every stage, including both Q15 RoPE products.
        phase_l1=np.abs(shared["cos"].astype(np.int64))+np.abs(shared["sin"].astype(np.int64))
        head_bound=128*((int(phase_l1.max())*(1<<23)+(1<<14))>>15)
        if head_bound>np.iinfo(np.int32).max:
            raise ValueError("phase table exceeds the signed H128 bound")
        self.gumbel=shared["gumbel"]
        self.tab={k:to_gpu(v) for k,v in shared.items() if k!="gumbel"}
        self.down_signs=self.tab["sign_down"].repeat(7)
        self.kernels=Kernels()
        fused.setup(self)
        self.layers=[self.load_layer(i) if layers is None or i in layers else None for i in range(self.config["layers"])]
        if ends:
            self.embedding=self.weight("embedding")
            self.head=self.weight("head")
            hp=read_npz(self.root/"head.npz")
            self.head_m=int(hp["head_m"])
            if not np.all((hp["head_shift"]>0)&(hp["head_shift"]<28)):
                raise ValueError("head shift outside verified store domain")
            self.head_shift=to_gpu(hp["head_shift"],torch.int32)
        self.counters=torch.zeros((len(SITES),257),device="cuda",dtype=torch.int64)
        self.trace=None
        for layer504 in self.layers:
            if layer504 is not None:
                for weight504 in (layer504.qkv,layer504.o,layer504.gu,layer504.down):
                    _bind504(weight504)
        if ends:_bind504(self.head)
        self.prefill501=os.environ.get("PREFILL501","bounded")
        if self.prefill501 not in ("full","bounded","v1"):raise ValueError(self.prefill501)
        self.early=True
        self.short_limit=736 if bits==6 else 800
        self.fast_prompt_limit=513 if torch.cuda.get_device_properties(0).shared_memory_per_block_optin>=110592 else 257

    def weight(self,name):
        return to_gpu(np.load(self.root/(name+".npy"),allow_pickle=False))

    def load_layer(self,i):
        stem=f"L{i:02d}."
        p=read_npz(self.root/(stem+"params.npz"))
        pk=read_npz(self.root/(stem+f"k{self.bits}.npz"))
        names=("q","k","v","o","gate","up","down")
        shifts={n:to_gpu(p[n+"_shift"],torch.int32) for n in names}
        m={n:int(p[n+"_m"]) for n in names}
        w=lambda n:self.weight(stem+n)
        qr=torch.cat([w("q"),w("k"),w("v")])
        gu=torch.cat([w("gate"),w("up")])
        gain9=(int(pk["C"]) << pk["class"]) << 9
        check_layer(p,pk,gain9)
        if np.any(gain9<=0) or np.any(gain9>np.iinfo(np.uint32).max):
            raise ValueError("enrolled mass gain exceeds multiply-high domain")
        if not (1<=int(p["product_m"])<=65535 and 18<=int(p["product_shift"])<=47):
            raise ValueError("down-input product gain outside signed fast-store domain")
        return SimpleNamespace(i=i,qkv=qr,gu=gu,o=w("o"),down=w("down"),m=m,sh=shifts,
            qgain=torch.cat([rounded_gain(m[n],p[n+"_shift"]) for n in ("q","k","v")]),
            ogain=rounded_gain(m["o"],p["o_shift"]-2),dgain=rounded_gain(m["down"],p["down_shift"]-2),
            rotm=to_gpu(np.r_[pk["q_rot_m"],pk["k_rot_m"]],torch.int64),
            rots=to_gpu(np.r_[pk["q_rot_shift"],pk["k_rot_shift"]],torch.int32),
            rotation_gain=rounded_gain(np.r_[pk["q_rot_m"],pk["k_rot_m"]],np.r_[pk["q_rot_shift"],pk["k_rot_shift"]]),
            cls=to_gpu(pk["class"],torch.int32),gain9=to_gpu(gain9.astype(np.uint32).view(np.int32)),C=int(pk["C"]),
            mo=to_gpu(np.repeat(p["omix_m"],4),torch.int32),
            so=to_gpu(np.repeat(p["omix_shift"],4),torch.int32),
            gate_gain=rounded_gain(m["gate"],p["gate_shift"]),up_gain=rounded_gain(m["up"],p["up_shift"]),
            pm=int(p["product_m"]),ps=int(p["product_shift"]),
            e=int(self.config["bos_down_refine"][i]))

    def cache(self,batch,capacity,*,panel=False):
        if batch<1 or not 1<=capacity<=16384:
            raise ValueError("batch or cache capacity outside W1 domain")
        def alloc(shape,dtype):
            return torch.empty(shape,device="cuda",dtype=dtype)
        return [(alloc((batch,capacity,8,160 if self.bits==6 else 144),torch.uint8),
                 alloc((batch,8,128),torch.int16),alloc((batch,8,128),torch.int16)) for _ in self.layers]

    def clip(self,word,lo,hi,site):
        self.counters[site,0].add_(torch.count_nonzero((word<lo)|(word>hi)))
        return word.clamp(lo,hi)

    def wide_norm(self,r,site):
        x=r.long()
        ss=(x*x).sum(-1,keepdim=True)+self.config["epsilon"]
        t=ss.double().sqrt().long()
        t-=(t*t>ss).long()
        t+=((t+1)*(t+1)<=ss).long()
        rho=(1<<27)//t.clamp_min(1)
        return self.clip(rounded(x*rho,12),-32768,32767,site).short()

    def wide_layer(self,layer,r,a,cache,save=None):
        """Absolute position zero. Preserve refinement on both sides of each store."""
        l=layer
        rec,k0,v0=cache
        def select(name,z,extra=0):
            return rounded(z*l.m[name],l.sh[name]+4-extra)
        def put(name,x):
            if save is not None: save[name]=x
            return x
        def wclip(x,site):
            return self.clip(x,-32768,32767,site).short()
        self.mark("QKV")
        q,k,v=wide_mm(a,l.qkv).split([4096,1024,1024],dim=1)
        for name,z,start,heads in (("q",q,0,32),("k",k,32,8)):
            y=self.clip(select(name,z),-(1<<23),(1<<23)-1,0).view(-1,heads,128)
            put(name+"_pre",y)
            u,vv=y.chunk(2,dim=-1)
            c,s=self.tab["cos"][0],self.tab["sin"][0]
            y=put(name+"_rope",torch.cat((rounded(c*u-s*vv,15),rounded(s*u+c*vv,15)),dim=-1))
            y=put(name+"_hadamard",hadamard(y,self.tab["sign_head"]))
            y=put(name,wclip(rounded(y*l.rotm[start:start+heads,None],l.rots[start:start+heads,None]-4),0))
            if name=="k": k0.copy_(y)
        v0.copy_(wclip(select("v",v,4),0).view(-1,8,128))
        put("v",v0)
        self.mark("prefill_attention")
        mix=torch.empty_like(r)
        self.kernels.call("s_decode_zero",v0,l.mo,l.so,mix,len(r)*8,self.counters[1])
        put("o_input",mix)
        self.mark("O")
        mid=put("mid",wclip(r.long()+select("o",wide_mm(mix,l.o),2),3))
        a=put("norm2",self.wide_norm(mid,3))
        self.mark("gate_up")
        g,u=wide_mm(a,l.gu).chunk(2,dim=1)
        g=put("gate",wclip(select("gate",g),4)).long()
        u=put("up",wclip(select("up",u),4)).long()
        f=put("silu",torch.where(g< -2048,0,torch.where(g>=2048,g*4,self.tab["silu"][(g+2048).clamp(0,4095)])))
        prod=put("product",f*u)
        y=put("down_hadamard",hadamard(prod,self.tab["sign_down"]))
        d=put("down_input",wclip(rounded(y*l.pm,l.ps-l.e),4))
        self.mark("down")
        out=put("output",wclip(mid.long()+rounded(wide_mm(d,l.down)*l.m["down"],l.sh["down"]+l.e-2),5))
        a=self.wide_norm(out,5)
        self.mark("other")
        return out,a

    def norm(self,r,site,dot=None,shift=None,m=0):
        out=torch.empty_like(r) if dot is not None else None
        a=torch.empty_like(r,dtype=torch.int8)
        self.kernels.call("s_norm_high",r,dot,shift,m,self.config["epsilon"],out,a,len(r),self.counters[site])
        return (out if out is not None else r),a

    def mark(self,site):
        if self.trace is not None: self.trace(site)

    def layer(self,l,r,a,cache,pos,req,length=0,save=None,first=1,*,starts517=None):
        rec,k0,v0=cache
        rows=len(a)
        call=self.kernels.call
        def put(key,x):
            if save is not None: save[key]=x
            return x
        self.mark("QKV")
        q=torch.empty_like(a)
        if fused.eligible537('qkv',length,rows,_fast._active):
            fused.consume_qkv537(self,l,a,pos,req,q,rec,_packed504)
        else:
            z=plane_mm(a,l.qkv)
            sign=self.tab["sign_head"]
            call("s_qkv_high",self.bits,z,l.m["q"],l.m["k"],l.m["v"],l.qgain,pos,req,
                 self.tab["cos"],self.tab["sin"],sign,sign,l.rotm,l.rotation_gain,q,rec,rows,rec.shape[1],self.counters[0])
        put("q",q.view(-1,32,128))
        self.mark("prefill_attention" if length else "decode_attention")
        mix=torch.empty_like(q)
        span = (length and first!=1) or (not length and rec.shape[1]>1024)
        gain=l.cls if span or length>self.fast_prompt_limit else l.gain9
        common=(rec,q,k0,v0,gain,self.tab["mass"],l.mo,l.so,mix)
        if length and self.bits==6 and (span or length>self.fast_prompt_limit) and length-1>=64:
            from attn525 import prefill525
            width=length-1
            for lo in range(0,len(rec),8):
                hi=min(len(rec),lo+8)
                rr=slice(lo*width,hi*width)
                starts=starts517[lo:hi] if starts517 is not None else None
                prefill525(rec[lo:hi],q[rr],k0[lo:hi],v0[lo:hi],l.gain9,self.tab["mass"],
                           l.mo,l.so,mix[rr],self.counters[1],pos[rr],first,width,
                           starts525=starts,mode="eightt")
        elif not length and rec.shape[1]>1024 and self.bits==6:
            cap=rec.shape[1]
            # Per KV head, each tile needs 256 int4 scores, two int4 reductions,
            # 128 int4 partial values, and the head has two extra int4 BOS slots.
            work=q.new_empty((len(rec)*8*((256+2+128)*((cap+255)//256)+2)*16,),dtype=torch.uint8)
            call("s_long501",rec,q,k0,v0,l.gain9,self.tab["mass"],l.mo,l.so,mix,pos,
                 len(rec),cap,work,self.counters[2])
            del work
        elif span:
            call("s_span",self.bits,*common,len(rec),rec.shape[1],max(1,length-1),pos,l.C,self.counters[1 if length else 2])
        elif length:
            call("s_prefillP" if length<=self.fast_prompt_limit else "s_prefill",self.bits,*common,len(rec),rec.shape[1],length,l.C,self.counters[1])
        else:
            call("s_next",self.bits,int(self.early),*common,len(rec)*8,rec.shape[1],pos,l.C,self.counters[2])
        put("o_input",mix)
        self.mark("O")
        if fused.eligible537('o',length,rows,_fast._active):
            mid,a,_=fused.consume_o537(self,l,mix,r,_packed504)
        else:
            mid,a=self.norm(r,3,plane_mm(mix,l.o),l.ogain,l.m["o"])
        put("mid",mid);put("norm2",a)
        self.mark("gate_up")
        if fused.eligible(length,rows,_fast._active):
            return fused.mlp(self,l,a,mid,put,_packed504)
        gu=plane_mm(a,l.gu)
        d=torch.empty((rows,14336),device="cuda",dtype=torch.int8)
        call("s_gate_mulhi",gu,l.gate_gain,l.up_gain,l.m["gate"],l.m["up"],self.tab["silu"],
             self.down_signs,l.pm,l.ps,d,rows,self.counters[4])
        put("down_input",d)
        self.mark("down")
        r,a=self.norm(mid,5,plane_mm(d,l.down),l.dgain,l.m["down"])
        put("output",r)
        self.mark("other")
        return r,a

    def choose(self,a,wide=False,noise=None,with_words=False):
        z=wide_mm(a,self.head) if wide else plane_mm(a,self.head)
        return head_store(z,self.head_shift,self.head_m,wide,self.counters[6],noise,with_words)
