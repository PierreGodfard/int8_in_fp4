"""Enrol public position-zero precision from the calibration split's first token."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from checkpoint import rotate


def profile(cp, ids, cal):
    if len(set(map(int,ids)))!=1:
        raise ValueError("expected the shared calibration start ID")
    bos=int(ids[0])
    x=torch.from_numpy(cp.read("model.embed_tokens.weight",slice(bos,bos+1)))
    result=[]
    for i,scales in enumerate(cal["layers"]):
        def weight(name):
            return torch.from_numpy(cp.read(f"model.layers.{i}."+name+".weight"))
        def norm(x,gamma):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+cp.config["rms_norm_eps"])*weight(gamma)
        a=norm(x,"input_layernorm");v=F.linear(a,weight("self_attn.v_proj")).reshape(-1,128)
        mix=v.repeat_interleave(4,dim=0).reshape(1,-1)
        mid=x+F.linear(mix,weight("self_attn.o_proj"))
        a=norm(mid,"post_attention_layernorm")
        gate=F.linear(a,weight("mlp.gate_proj"));up=F.linear(a,weight("mlp.up_proj"))
        product=F.silu(gate)*up
        rot=rotate(product.numpy(),2048)
        x=mid+F.linear(product,weight("mlp.down_proj"))
        peak=float(np.max(np.abs(rot)))
        # Reserve one bit of signed16 headroom for differences in integer upstream states.
        f=min(4,max(-12,math.floor(math.log2(16383*scales["down"]/max(peak,1.e-20)))))
        result.append(dict(down_refine=f,peak=peak,mid_peak=float(np.max(np.abs(rotate(mid.numpy(),4096)))),
                           out_peak=float(np.max(np.abs(rotate(x.numpy(),4096))))))
    return result
