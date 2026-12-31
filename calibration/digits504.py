"""AWE (arXiv 2609.24519 VI-A) for full signed INT8. Pure stdlib oracle."""
import itertools
import struct

# Values here are twice the actual E2M1 value. Canonical positive zero.
POS = (0, 1, 2, 3, 4, 6, 8, 12)
CODES = {s*v: i+(8 if s<0 else 0) for s in (-1,1) for i,v in enumerate(POS)}
COEFF = (37,518,2072,-7,-28,-392)
WEIGHTS = ((1,14,56),(1,4,56))
# E4M3 block scales multiply the encoded halves. One row per operand.
SCALES = ((2,4,8,2,4,8), (2,14,28,2,4,28))
LIMIT = 14336


def planes():
    rows={}
    for a,b,c in itertools.product(CODES,repeat=3):
        x=a+7*b+28*c
        p=(a,b,c,a-2*b,a-2*c,b-c)
        if not (-128<=x<128 and all(t in CODES for t in p)):continue
        u,v=norms(p)
        score=max(u,v),u,v,p
        if x not in rows or score<rows[x]:
            rows[x]=score
    assert len(rows)==256
    return {i:r[-1] for i,r in rows.items()}


def norms(p):
    return tuple(sum(y*y*w for y,w in zip(p[j*3:],weights)) for j,weights in enumerate(WEIGHTS))


def encode(p):
    return sum(CODES[x]<<(4*i) for i,x in enumerate(p))


def decode(n):
    return (-1 if n&8 else 1)*POS[n&7]


def scale_code(s):
    # All factors are normal E4M3 values.
    for code in range(8,127):
        if (8+(code%8))*2.0**(code//8-10)==s:return code
    raise ValueError(s)


def test():
    table=planes()
    for i,p in table.items():
        w=encode(p)
        assert tuple(decode(w>>4*j) for j in range(6))==p
        assert p[0]+7*p[1]+28*p[2]==i
    bounds=tuple(max(arr) for arr in zip(*(norms(p) for p in table.values())))
    assert max(bounds)*LIMIT<=2**24
    assert (37*bounds[0]+7*bounds[1])*LIMIT < 2**31
    for a,b,w in zip(*SCALES, sum(WEIGHTS,())):
        assert a*b==4*w and a%2==b%2==0
        scale_code(a);scale_code(b)
    for x,p in table.items():
        for y,q in table.items():
            products=[a*b for a,b in zip(p,q)]
            assert sum(v*w for v,w in zip(products,COEFF))==2*x*y
            diag=sum(v*w for v,w in zip(products,WEIGHTS[0]))
            diff=sum(v*w for v,w in zip(products[3:],WEIGHTS[1]))
            assert 37*diag-7*diff==2*x*y
    # A naive one-accumulator cast is wrong even on a legal narrow plane.
    s=4095*127**2+126*127
    assert int(struct.unpack('f',struct.pack('f',s))[0])!=s
    return dict(codes=len(table),pairs=len(table)**2,
        max_norms=bounds,partial_bounds=[v*LIMIT for v in bounds],
        int32_bound=(37*bounds[0]+7*bounds[1])*LIMIT,
        block_scales=[[scale_code(x) for x in r] for r in SCALES])


if __name__=='__main__':
    print(test())
