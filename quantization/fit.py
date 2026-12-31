"""Fit scales on the independent corpus with FP32 CUDA."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint import Checkpoint, SEED, rope_freq, signs
from bos_profile import profile
from verify import check_source, check_file, PINS


def mse_step(sample, qmax):
    """Rows are heads, columns are sampled lanes. Search coarse to fine by clip."""
    ans = []
    for row in np.abs(sample):
        maximum = max(1.e-8, float(row.max()))
        steps = maximum / qmax * np.geomspace(.0125, 1., 72)
        errs = []
        for s in steps:
            reconstructed = np.minimum(np.floor(row / s + .5), qmax) * s
            errs.append(np.mean((reconstructed - row) ** 2))
        ans.append(float(steps[np.argmin(errs)]))
    return np.array(ans)


def sampled(x, heads, block, rng, bits):
    n,width=x.shape; lanes=width//heads
    ix=rng.integers(0,n*lanes,size=min(32768,n*lanes))
    token=torch.from_numpy(ix//lanes).cuda()
    lane=torch.from_numpy(ix%lanes).cuda()
    group=torch.arange(heads,device='cuda')[None,:]*(lanes//block)+(lane//block)[:,None]
    out=[]
    sg=torch.from_numpy(signs(block)).cuda()
    for lo in range(0,len(ix),1024):
        sl=slice(lo,lo+1024)
        v=x.view(n,-1,block)[token[sl,None],group[sl]]*sg
        n2=1
        while n2<block:
            t=v.view(-1,2,n2)
            a,b=t.unbind(1)
            v=torch.stack((a+b,a-b),dim=1)
            n2*=2
        v=v.view(-1,heads,block)
        col=(lane[sl]%block)[:,None,None].expand(-1,heads,1)
        out.append(v.gather(2,col).squeeze(2)*float(np.float32(block**-.5)))
    a=torch.cat(out).T.cpu().numpy()
    return mse_step(a,(1<<(bits-1))-1)

@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    if len(sys.argv) != 3:
        raise SystemExit("usage: fit.py BF16_CHECKPOINT WORK_DIR")
    root = Path(sys.argv[2])
    check_file(root/'tokens.npz', PINS['tokens'])
    check_source(Path(sys.argv[1]))
    cp=Checkpoint(Path(sys.argv[1]))
    cfg=cp.config
    with np.load(root/'tokens.npz') as f: seq=[f[k] for k in f.files]
    lens=[len(x) for x in seq]
    flat=torch.from_numpy(np.concatenate(seq)).long()
    emb=cp.read('model.embed_tokens.weight')
    hidden=torch.from_numpy(emb)[flat].cuda()
    del emb
    pos=torch.from_numpy(np.concatenate([np.arange(n) for n in lens])).cuda()
    ordinary=pos!=0
    phase=np.arange(max(lens))[:,None]*rope_freq(cfg)
    cs,sn=[torch.from_numpy(x.astype('float32')).cuda()[pos,None] for x in (np.cos(phase),np.sin(phase))]
    rng=np.random.default_rng(SEED)
    res=dict(seed=SEED,sequences=len(seq),positions=sum(lens),layers=[])
    for i in range(cfg['num_hidden_layers']):
        def w(name):
            return torch.from_numpy(cp.read(f'model.layers.{i}.{name}.weight')).cuda()
        def norm(x,g):
            return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+cfg['rms_norm_eps'])*g
        a=norm(hidden,w('input_layernorm'))
        def proj(a,name):
            return F.linear(a,w(name))
        q,k,v=[proj(a,'self_attn.'+name+'_proj').view(len(flat),h,128) for name,h in [('q',32),('k',8),('v',8)]]
        def rope(x):
            l,r=x.chunk(2,dim=-1)
            return torch.cat((l*cs-r*sn,r*cs+l*sn),dim=-1)
        q,k=rope(q),rope(k)
        oo=[]
        for qq,kk,vv in zip(q.split(lens),k.split(lens),v.split(lens)):
            o=F.scaled_dot_product_attention(qq.transpose(0,1)[None],kk.repeat_interleave(4,1).transpose(0,1)[None],
                  vv.repeat_interleave(4,1).transpose(0,1)[None],is_causal=True)
            oo.append(o[0].transpose(0,1).reshape(-1,4096))
        o=torch.cat(oo);del oo
        hidden=hidden+proj(o,'self_attn.o_proj')
        a=norm(hidden,w('post_attention_layernorm'))
        product=F.silu(proj(a,'mlp.gate_proj'))*proj(a,'mlp.up_proj')
        hidden=hidden+proj(product,'mlp.down_proj')
        q,k,v=[x.reshape(len(flat),-1)[ordinary] for x in (q,k,v)]
        entry=dict(q=sampled(q,32,128,rng,8).tolist(),k5=sampled(k,8,128,rng,5).tolist(),
                   k6=sampled(k,8,128,rng,6).tolist(),v=sampled(v,8,128,rng,4).tolist(),
                   o=sampled(o[ordinary],1,128,rng,8).item(),down=sampled(product[ordinary],1,2048,rng,8).item())
        del q,k,v,o,product,a
        res['layers'].append(entry)
        print('calibrated',i,flush=True)
    (root/'calibration.json').write_text(json.dumps(res,sort_keys=True,indent=2)+'\n')
    check_file(root/'calibration.json', PINS['calibration'])
    bos=profile(cp,[x[0] for x in seq],res)
    (root/'bos.json').write_text(json.dumps(bos,indent=2)+'\n')
    check_file(root/'bos.json', PINS['bos'])


if __name__=='__main__':run()
