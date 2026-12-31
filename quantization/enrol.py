"""Enrol a whole checkpoint. Only the emitted integer arrays enter the forward pass."""
import json
import math
import os

import numpy as np

from checkpoint import rope_freq, rotate, signs
from verify import sha


def gain(value):
    """Positive dyadic with a 16-bit significand, nearest with an upward half tie."""
    values = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("positive finite gain required")
    frac, exp = np.frexp(values)
    m = np.floor(frac*65536+.5).astype(np.int64)
    carry = m == 65536
    return m >> carry.astype(np.int64), (16 - exp.astype(np.int64) - carry)


def canonical(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def write_params(path, values, verify=False):
    if verify:
        with np.load(path,allow_pickle=False) as actual:
            if set(actual.files)!=set(values): raise ValueError("wrong parameter names: "+str(path))
            for key,value in values.items():
                np.testing.assert_array_equal(actual[key],np.asarray(value),strict=True,err_msg=str(path)+"/"+key)
        return
    # numpy writes stored ZIP members in insertion order with fixed dates.
    np.savez(path, **{key:np.asarray(values[key]) for key in sorted(values)})


def quantise(w, m, shift):
    base = math.ldexp(float(m), -int(shift))
    target = np.max(np.abs(w),axis=1).astype(np.float64) / 127
    ex = np.ceil(np.log2(np.maximum(target/base,2.**-20))).astype(np.int64)
    step = np.ldexp(base,ex)[:,None].astype(np.float32)
    def candidate(step):
        code = np.clip(np.floor(w/step + np.float32(.5)), -127, 127).astype(np.int8)
        err = w - code*step
        return code, np.sum(err*err,axis=1,dtype=np.float64)
    coarse, err = candidate(step)
    fine, err2 = candidate(step*np.float32(.5))
    choose = err2 <= err
    coarse[choose] = fine[choose]
    return coarse, shift-ex+choose.astype(np.int64)


def matrix(out, name, prefix, p, shape, generate, verify=False):
    path=out/(prefix+name+".npy")
    dest = np.load(path,mmap_mode="r") if verify else np.lib.format.open_memmap(path,mode="w+",dtype=np.int8,shape=shape)
    if dest.shape!=shape or dest.dtype!=np.int8: raise ValueError("wrong matrix geometry: "+str(path))
    shifts = np.empty(shape[0],dtype=np.int64)
    # The first row tile sets the one free matrix base. Row gains then share its mantissa.
    for j in range(0,shape[0],256):
        tile = generate(slice(j,min(j+256,shape[0])))
        if not j:
            typical = max(2.**-40,float(np.median(np.max(np.abs(tile),axis=1)))/127)
            m, shift = gain(typical)
        code, shifts[j:j+len(tile)] = quantise(tile,m,shift)
        if verify:
            np.testing.assert_array_equal(dest[j:j+len(tile)],code,strict=True,err_msg=str(path))
        else:
            dest[j:j+len(tile)] = code
    if not verify: dest.flush()
    p[name+"_m"], p[name+"_shift"] = m, shifts


def ladder(q, k, head_dim):
    """Choose base in log space, fit four adjacent exponents to Q*K targets."""
    products = q*np.repeat(k,len(q)//len(k))
    # Include the endpoints and deterministic tie handling in the calibration definition.
    logs = np.log2(products)
    candidates = np.linspace(logs.min()-3,logs.max(),513)
    diff = logs[None,:]-candidates[:,None]
    classes = np.clip(np.floor(diff+.5),0,3).astype(np.int64)
    best = int(np.argmin(((diff-classes)**2).mean(1)))
    base, cls = 2.**candidates[best], classes[best]
    C = int(np.floor(base*64./(math.sqrt(head_dim)*math.log(2))*(1<<24)+.5))
    if not 1 <= C < 1<<31:
        raise ValueError("gap coefficient out of range")
    return base*np.exp2(cls)/np.repeat(k,len(q)//len(k)), cls, C


def tables(config, length, down_block):
    d = config["hidden_size"]//config["num_attention_heads"]
    phase = np.outer(np.arange(length,dtype=np.float64),rope_freq(config))
    gate = np.arange(-2048,2048)/256.
    u = (np.arange(65536)+.5)/65536
    rnd = lambda x: np.floor(x+.5).astype(np.int32)
    return dict(cos=rnd(np.cos(phase)*32768),sin=rnd(np.sin(phase)*32768),
                mass=rnd(2047*np.exp2(-np.arange(769)/64.)),
                silu=rnd(1024*gate/(1+np.exp(-gate))),gumbel=rnd(-4096*np.log(-np.log(u))),
                sign_res=signs(config["hidden_size"]),sign_head=signs(d),sign_down=signs(down_block))


def enrol(checkpoint, cal, out, context, down_block=2048, residual_fraction=8, reuse=None, bos_fit=None, verify=False):
    if not verify: out.mkdir(parents=True,exist_ok=False)
    cfg = checkpoint.config
    D,I,H,KV,L,V = (cfg[k] for k in ("hidden_size","intermediate_size","num_attention_heads","num_key_value_heads","num_hidden_layers","vocab_size"))
    d = D//H
    conf = dict(schema="format-s-239-v1",heads=H,kv_heads=KV,head_dim=d,layers=L,hidden=D,
                intermediate=I,down_block=down_block,epsilon=int(math.floor(D*cfg["rms_norm_eps"]*65536+.5)),
                max_context=context,logit_fraction=12,calibration_seed=cal["seed"])
    if residual_fraction != 8:
        conf.update(schema="format-s-239-r"+str(residual_fraction), residual_fraction=residual_fraction,
                    epsilon_ordinary=int(math.floor(D*cfg["rms_norm_eps"]*2**(2*residual_fraction)+.5)))
    if bos_fit is not None:
        conf.update(schema="format-s-239-wide-v2",zero_fraction=residual_fraction,
                    epsilon=int(math.floor(D*cfg["rms_norm_eps"]*2**(2*residual_fraction)+.5)),
                    bos_down_refine=[entry["down_refine"] for entry in bos_fit])
    if verify:
        if (out/"config.json").read_bytes()!=canonical(conf): raise ValueError("config mismatch")
    else:
        (out/"config.json").write_bytes(canonical(conf))
    if reuse is None:
        write_params(out/"shared.npz",tables(cfg,context,down_block),verify)
    emb = np.load(out/"embedding.npy",mmap_mode="r") if verify else np.lib.format.open_memmap(out/"embedding.npy",mode="w+",dtype="<i2",shape=(V,D))
    for j in range(0,V,512):
        v = rotate(checkpoint.read("model.embed_tokens.weight",slice(j,min(j+512,V))),D)
        codes=np.clip(np.floor(v*(1<<residual_fraction)+.5),-32768,32767).astype(np.int16)
        if verify: np.testing.assert_array_equal(emb[j:j+len(v)],codes,strict=True)
        else: emb[j:j+len(v)] = codes
    if not verify: emb.flush()
    if reuse is not None:
        # The baseline weights already output both residual joins in 2^-8 units.
        # The extra power of two enters their store shifts, so their bytes are shared.
        old = json.loads((reuse/"manifest.json").read_text())
        for name in old:
            if name not in ("embedding.npy","config.json"):
                src = reuse/name
                if sha(src) != old[name]: raise ValueError("source hash mismatch: "+name)
                os.link(src,out/name)
        hashes={f.name:sha(f) for f in sorted(out.iterdir())}
        (out/"manifest.json").write_bytes(canonical(hashes))
        return
    for i,c in enumerate(cal["layers"]):
        prefix=f"L{i:02d}."
        ref=f"model.layers.{i}."
        p={}
        gamma = checkpoint.read(ref+"input_layernorm.weight")
        mlpg = checkpoint.read(ref+"post_attention_layernorm.weight")
        vstep = np.asarray(c["v"])
        for name in ("q","k","v","o","gate","up","down"):
            group = "self_attn." if name in ("q","k","v","o") else "mlp."
            w = checkpoint.read(ref+group+name+"_proj.weight")
            if name in ("q","k","v","gate","up"):
                w *= (gamma if name in ("q","k","v") else mlpg)[None,:]
                w = rotate(w,D)
                if name=="v":
                    w = rotate(w.T,d).T
                    scale = (1./(32*np.repeat(vstep,d)))[:,None]
                else:
                    scale = (4096 if name in ("q","k") else 256)/32
            else:
                w = rotate(w,d if name=="o" else down_block)
                w = rotate(w.T,D).T
                scale = 256*c["o" if name=="o" else "down"]
            w = np.asarray(w * np.asarray(scale,np.float32),dtype=np.float32,order="C")
            matrix(out,name,prefix,p,w.shape,lambda rows:w[rows],verify)
            del w
        p["product_m"],p["product_shift"]=gain(1./(1024*256*math.sqrt(down_block)*c["down"]))
        p["omix_m"],p["omix_shift"]=gain(vstep/(4096*c["o"]))
        write_params(out/(prefix+"params.npz"),p,verify)
        for bits in (6,5):
            kstep=np.asarray(c[f"k{bits}"])
            qstep,cls,C=ladder(np.asarray(c["q"]),kstep,d)
            pk=dict(C=np.int64(C),**{"class":cls})
            for name, step in (("q",qstep),("k",kstep)):
                pk[name+"_rot_m"],pk[name+"_rot_shift"]=gain(1./(4096*math.sqrt(d)*step))
            write_params(out/(prefix+f"k{bits}.npz"),pk,verify)
        print(f"enrolled layer {i}",flush=True)
    p={}
    gamma=checkpoint.read("model.norm.weight")
    def head_tile(rows):
        return rotate(checkpoint.read("lm_head.weight",rows)*gamma[None,:],D)*np.float32(4096/32)
    matrix(out,"head","",p,(V,D),head_tile,verify)
    write_params(out/"head.npz",p,verify)
    hashes = {f.name:sha(f) for f in sorted(out.iterdir()) if f.name not in ("manifest.json","provenance.json")}
    if verify:
        if (out/"manifest.json").read_bytes()!=canonical(hashes): raise ValueError("manifest mismatch")
    else:
        (out/"manifest.json").write_bytes(canonical(hashes))
    print("manifest sha256",sha(out/"manifest.json"),flush=True)
