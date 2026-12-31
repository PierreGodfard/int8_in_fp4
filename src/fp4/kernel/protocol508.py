"""508 wire format and shape/rail contract. No torch or CUDA dependency."""
from hashlib import file_digest, sha256
import json
from statistics import median

PAIRS = ((4096,6144),(4096,4096),(4096,28672),(14336,4096),(4096,128256))
PRIMARY = [(m,k,n) for m in (8,1,32,64,512,2048) for k,n in PAIRS if n != 128256 or m <= 64]
SHAPES_SHA = "2f5a40b47b667ec4a3c9a8136b36da0837d0e6aecebc7ab86a062be279e3d39c"
RUNTIME = ("fast508.py","fast508.cu","protocol508.py","fp4504.py","fp4504.cu","digits504.py")
SOURCES = RUNTIME + ("bench508.py","KERNEL-SPEC.md","served-shapes.json","bench504.py","install504.py",
                     "aggressive/cross.py","aggressive/cross.cu","aggressive/layout.py")
PRIOR = {
    "served-shapes.json":"69bab527f425a9f6f395186ba9c40556006be838e683106439f8895177a8e180",
    "aggressive/cross.py":"e338377f19799ec8056c4693079087e8f3c2d26387b600a5372d274006e9a647",
    "aggressive/cross.cu":"64fca954118566fddf6569c67a7750b2f645ba00daa84d835115c0ad8ef1e2b7",
    "aggressive/layout.py":"8a89164731d01e9c1bee7c62625daf8cff22f17d50c954e1c40fa2829b0df9ee"
}
ATTR = ("algo","tile","stages","splitk","reduction","cluster","swizzle","custom","workspace","cublasLt")
# Reference digits independently fixed before replay. Negative signs negate all six.
DIGITS = {1:(1,0,0,1,1,0), 108:(3,3,3,-3,-3,0), 115:(-4,1,4,-6,-12,-3),
          124:(12,4,3,4,6,1), 127:(8,1,4,6,0,-3)}
RAILS = {"reuse":((124,108),(127,108)), "six":((115,1),(127,1))}


def check(x, msg):
    if not x:
        raise ValueError(msg)


def compact(x):
    return json.dumps(x, separators=(",",":"), allow_nan=False)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def digest(obj):
    return sha256(compact(obj).encode()).hexdigest()


def registry(path):
    check(sha(path) == PRIOR["served-shapes.json"], "served shape manifest")
    prior = json.loads(path.read_text())["fp4"]
    served = [(r["m"],r["k"],r["n"]) for r in prior]
    check(len(set(served)) == len(prior) == 130, "registry count")
    ordered = list(dict.fromkeys(PRIMARY + served))
    check(digest(ordered)=="08cf209bdb46e7987e6933ad5e0eccdf5408072a7b60461ed038c2d61e90c6db","original shape order")
    ordered.extend((m,k,n) for m in (48, 63, 499, 903, 1023, 1663, 3992, 4515, 6652, 7224, 7984, 8127, 8184) for k,n in PAIRS if n!=128256)
    check(len(ordered)==len(set(ordered))==186,"expanded 527 registry")
    check(digest(ordered)==SHAPES_SHA,"shape order")
    return ordered


def copies(m,k,n):
    return ((256<<20)+k*n-1)//(k*n) if m<=96 else 1


def geometry(mode,m,k,n):
    check(0<m<=16384 and 0<k<=14336 and 0<n<=131072, (m,k,n))
    check(mode=="six" or (mode=="reuse" and m<=2048), mode)
    mp = ((m*(3 if mode=="reuse" else 1)+31)//32)*32
    kp = (k+63)//64*64
    np = ((n+31)//32)*32*(3 if mode=="reuse" else 1)
    check(mp*np<2**31-512, (mp,np))
    return mp,kp,np


def lut_entry(v):
    # 504 LUT has nibbles 0..5. 508 needs (0,3), (1,4), (2,5).
    return sum(((v>>(4*i))&15) << (8*(i%3)+4*(i//3)) for i in range(6))


def tiles(mode,m,k,fill,unit,phase):
    def squares(x):
        a = DIGITS[x]
        if mode=="reuse":
            return [i*j for i in a[:3] for j in a[:3]]
        return [a[0]**2 + 14*a[1]**2 + 56*a[2]**2,
                a[3]**2 + 4*a[4]**2 + 56*a[5]**2]
    numbers = [(k-1)*p+q for p,q in zip(squares(fill),squares(unit),strict=True)]
    numbers.append((k-1)*fill**2+unit**2)
    return [[[phase*(-1)**(i+j)*v for j in range(2)] for i in range(min(m,2))] for v in numbers]


def select(candidates):
    best = min(candidates,key=lambda row:(median(row["us"]),row["mode"],row["candidate"]))
    return {k:best[k] for k in ("mode","candidate","plans")}


def validate_row(row,versions):
    mode = row["mode"]
    mp,kp,np = geometry(mode,*row["shape"])
    check(mode=="six" or row["shape"][0]<=96, "reuse threshold")
    check(0<=row["candidate"]<4, "candidate")
    check(len(row["plans"]) == (1 if mode=="reuse" else 2), "call count")
    for p in row["plans"]:
        check((p["m"],p["k"],p["n"]) == (mp,kp if mode=="reuse" else 3*kp,np),p)
        check(p["splitk"]==1 and p["reduction"]==0 and p["workspace"]<=32<<20, p)
        check(p["cublasLt"] in versions and 0<len(bytes.fromhex(p["blob"]))<=128, p)
