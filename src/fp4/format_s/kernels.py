"""Typed bindings and exact head selection for the enrolled Format S kernel."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
import torch
import triton
import triton.language as tl
from select201 import _winner

P, I, L = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
ROOT = Path(__file__).resolve().parent


def library(name):
    arch = "sm_" + "".join(map(str, torch.cuda.get_device_capability()))
    source = ROOT / (name + ".cu")
    digest = hashlib.sha256(source.read_bytes() + (ROOT/"audit.cuh").read_bytes())
    if name.startswith("prefill") or name.startswith("decode_"):
        digest.update((ROOT/"attnS.cu").read_bytes())
    target = Path(tempfile.gettempdir()) / f"s244-{name}-{arch}-{digest.hexdigest()[:16]}.so"
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=target.parent,suffix=".so") as tmp:
            subprocess.run(["nvcc","-O3","-arch="+arch,"-shared","-Xcompiler","-fPIC",str(source),"-o",tmp.name],check=True)
            # A private temporary name prevents concurrent compilers from exposing a partial DSO.
            import os
            link = tmp.name + ".ready"
            os.link(tmp.name,link)
            os.replace(link,target)
    return ctypes.CDLL(str(target))


class Kernels:
    def __init__(self):
        self.funs = {}
        self.bind("decode_501","s_long501",[P]*10+[I,I,P,P,P])
        self.bind("prefill501","s_pre501",[P]*9+[I,I,I,P,P,P,P,I,P])
        self.bind("prefill498","s_tiles",[P]*9+[I,I,I,P,P,P,P])
        self.bind("norm_high","s_norm_high",[P,P,P,L,I,P,P,I,P,P])
        self.bind("qkv_high","s_qkv_high",[I,P,L,L,L]+[P]*11+[I,I,P,P])
        self.bind("gate_mulhi","s_gate_mulhi",[P,P,P,L,L,P,P,L,I,P,I,P,P])
        self.bind("attnS","s_decode_zero",[P]*4+[I,P,P])
        self.bind("attnS","s_decode",[I,I]+[P]*9+[I,I,P,L,P,P])
        self.bind("decode_next","s_next",[I,I]+[P]*9+[I,I,P,L,P,P])
        self.bind("prefill_fast","s_prefillP",[I]+[P]*9+[I,I,I,L,P,P])
        self.bind("prefill240","s_span",[I]+[P]*9+[I,I,I,P,L,P,P])
        self.bind("prefill240","s_prefill",[I]+[P]*9+[I,I,I,L,P,P])

    def bind(self,src,name,types):
        f=getattr(library(src),name)
        f.argtypes=types
        f.restype=I
        self.funs[name]=f

    def call(self,name,*args):
        argv=[x.data_ptr() if isinstance(x,torch.Tensor) else x for x in args]
        rc=self.funs[name](*argv,torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"{name} returned {rc}")


@triton.jit
def _head(Z, SHIFT, NOISE, VALUES, IDS, WORDS, AUDIT, M:tl.constexpr, WIDE:tl.constexpr,
          VOCAB:tl.constexpr, NT:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)
    tile=tl.program_id(1)
    j=tile*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(Z+row*VOCAB+j,j<VOCAB,0).to(tl.int64)*M
    shift=tl.load(SHIFT+j,j<VOCAB,1)+WIDE
    # Every enrolled head shift is strictly positive.
    raw=(x+(1 << (shift-1)).to(tl.int64)) >> shift
    clips=tl.sum(((j<VOCAB)&((raw< -2147483648)|(raw>2147483647))).to(tl.int32),0)
    if clips:
        tl.atomic_add(AUDIT+tile%256,clips.to(tl.int64),sem="relaxed")
    word=tl.minimum(2147483647,tl.maximum(-2147483648,raw))
    if WORDS is not None:
        tl.store(WORDS+row*VOCAB+j,word,j<VOCAB)
    if NOISE is not None:
        word+=tl.load(NOISE+row*VOCAB+j,j<VOCAB,0).to(tl.int64)
    word=tl.where(j<VOCAB,word,-(1<<62))
    peak=tl.max(word,0)
    first=tl.min(tl.where((j<VOCAB)&(word==peak),j,VOCAB),0)
    tl.store(VALUES+row*NT+tile,peak)
    tl.store(IDS+row*NT+tile,first)


def head_store(z,shift,m,wide,audit,noise=None,with_words=False):
    rows,vocab=z.shape
    tiles=triton.cdiv(vocab,512)
    values=torch.empty((rows,tiles),device=z.device,dtype=torch.int64)
    indices=torch.empty_like(values,dtype=torch.int32)
    words=torch.empty_like(z,dtype=torch.int32) if with_words else None
    ids=torch.empty(rows,device=z.device,dtype=torch.int64)
    _head[(rows,tiles)](z,shift,noise,values,indices,words,audit,m,4 if wide else 0,vocab,tiles,512)
    _winner[(rows,)](values,indices,ids,tiles,triton.next_power_of_2(tiles))
    return ids,words
