"""Reproduce the paper arithmetic, packing counts and captured plan grid with the standard library."""
import csv
import itertools
import json
import struct
from fractions import Fraction
from pathlib import Path
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent / 'src' / 'fp4' / 'kernel'
DIGITS = (0, 1, 2, 3, 4, 6, 8, 12)
VALUES = set(DIGITS) | {-i for i in DIGITS}
WEIGHTS = (1, 14, 56, 1, 4, 56)
SCALES = ((2, 4, 8, 2, 4, 8), (2, 14, 28, 2, 4, 28))


def reconstruct(row):
    a, b, c = row
    return a + 7 * (b + 4 * c)


def sums(values):
    parts = [u * v for u, v in zip(WEIGHTS, values, strict=True)]
    return sum(parts[:3]), sum(parts[3:])


def encoding():
    # Among valid triples minimize the larger weighted square sum. Use the
    # same deterministic tie break as the byte table used in the experiments.
    by_byte = {}
    for a, b, c in itertools.product(VALUES, repeat=3):
        x = reconstruct((a, b, c))
        p = (a, b, c, a - 2*b, a - 2*c, b - c)
        if -128 <= x < 128 and set(p) <= VALUES:
            d, e = sums(t*t for t in p)
            entry = (max(d, e), d, e, p)
            by_byte[x] = min(entry, by_byte.get(x, entry))
    assert set(by_byte) == set(range(-128, 128))
    return {x: row[-1] for x, row in by_byte.items()}


def dot(x, w, table):
    pairs = [(table[i], table[j]) for i, j in zip(x, w, strict=True)]
    grid = [[sum(a[i] * b[j] for a, b in pairs) for j in range(3)] for i in range(3)]
    diagonal = [sum(a[i] * b[i] for a, b in pairs) for i in range(6)]
    d, e = sums(diagonal)
    direct = sum(i * j for i, j in zip(x, w, strict=True))
    # Stacking the three digit rows gives X_d W_d^T before the two lambda factors.
    lam = (1,7,28)
    assert sum(lam[i]*grid[i][j]*lam[j] for i in range(3) for j in range(3)) == direct
    # Concatenate actual scaled blocks to form the two length-3K dot products.
    for start, expected in ((0,d),(3,e)):
        lhs = [a[j]*SCALES[0][j]//2 for j in range(start,start+3) for a,b in pairs]
        rhs = [b[j]*SCALES[1][j]//2 for j in range(start,start+3) for a,b in pairs]
        assert len(lhs)==len(rhs)==3*len(x)
        assert sum(l*r for l,r in zip(lhs,rhs,strict=True)) == expected
    assert reconstruct([reconstruct(row) for row in grid]) == direct
    assert 37*d - 7*e == 2*direct
    print(x, w, 'grid', grid, 'six', diagonal, 'D E', d, e, 'result', direct)


def check_arithmetic():
    # Full E4M3 on the common 2**-9 grid, including subnormals (Section 2).
    units = 448 * 2**9
    assert units == 229376 and units.bit_length()+1 == 19
    assert (4096*units**2).bit_length()+1 == 49
    assert 4096*127**2 == 66064384
    assert 16384*2047*7 == 234766336
    assert [32*8*128*(k+v)//(8*1024) for k,v in ((8,8),(6,4),(5,4))] == [64,40,36]
    # Replacing the two doubled differences in Fig. 5 by plain differences.
    plain = {reconstruct((a,b,c)) for a,b,c in itertools.product(VALUES,repeat=3)
             if {a-b, a-c, b-c} <= VALUES}
    assert set(range(-128,128)) - plain == {75,89,103,125,-75,-89,-103,-125}
    table = encoding()
    assert table[75] == (-2,3,2,-8,-6,1)
    # The same dot product runs through Sections 1 and 2.
    x, w = (1, 2, 1), (5, 3, 5)
    terms = tuple(a*b for a, b in zip(x, w, strict=True))
    assert terms == (5, 6, 5)
    assert (sum(terms)+4)//8 == 2 and sum((v+4)//8 for v in terms) == 3
    alpha, beta, gamma = Fraction(1, 4), Fraction(1, 8), Fraction(1, 4)
    assert alpha*beta*sum(terms) == Fraction(1, 2)
    m = 1
    for step, shift in [(beta, 3), (2*beta, 2)]:
        assert alpha*step/gamma == Fraction(m, 1 << shift)
    assert table[10]==(3,1,0,1,3,1) and table[9]==(2,1,0,0,2,1)
    assert sums(a*b for a,b in zip(table[10],table[9]))==(20,80)
    dot([10],[9],table)
    assert [table[n][:3] for n in [45,-53,37,53]]==[(3,2,1),(-4,-3,-1),(2,1,1),(4,3,1)]
    assert table[45][3:]==(-1,1,1)
    assert (1<<24)==struct.unpack('f',struct.pack('f',(1<<24)+1))[0]
    assert tuple(a*b for a, b in zip(*SCALES)) == tuple(4*w for w in WEIGHTS)
    for x in [45, 37, -53, 53, -128, 127]:
        print('byte', x, 'digits and differences', table[x])
    dot([45], [-53], table)
    dot([37], [53], table)
    dot([45, 37], [-53, 53], table)
    largest = [0, 0]
    for x, a in table.items():
        for w, b in table.items():
            assert reconstruct([reconstruct([i*j for j in b[:3]]) for i in a[:3]]) == x*w
            # Check each colored pair as printed, before collecting terms in D and E.
            aa,bb,cc,ab_diff,ac_diff,bc_diff = [i*j for i,j in zip(a,b)]
            ab = 7*(a[0]*b[1]+a[1]*b[0])
            ac = 28*(a[0]*b[2]+a[2]*b[0])
            bc = 196*(a[1]*b[2]+a[2]*b[1])
            assert 2*ab == 7*(aa+4*bb-ab_diff)
            assert ac == 14*(aa+4*cc-ac_diff)
            assert bc == 196*(bb+cc-bc_diff)
            assert aa+49*bb+784*cc+ab+ac+bc == x*w
            d, e = sums([i*j for i, j in zip(a, b)])
            assert 37*d - 7*e == 2*x*w
            # Bound even an arbitrary partial accumulation by absolute products.
            abs_d, abs_e = sums([abs(i*j) for i, j in zip(a, b)])
            largest = [max(largest[0], abs_d), max(largest[1], abs_e)]
    print('signed input pairs checked', len(table)**2)
    print('weighted per-position bounds', largest)
    print('max six-product numerator bound at K = 14336', (37*largest[0]+7*largest[1])*14336)
    for k in [4096, 14336]:
        bounds = [k*i for i in [12**2] + largest]
        assert max(bounds) <= 2**24 and 37*bounds[1] + 7*bounds[2] < 2**31
        print('K', k, 'max INT8 dot', k*128**2, 'FP32 bounds (one grid cell, D, E)', bounds,
              'FP32 consecutive limit', 2**24)
    return table


def check_sizes(geometry=None):
    k, n = 4096, 28672
    print('gate/up weight MiB, excluding scales, INT8 then 3 and 6 digits',
          [k*n*bits/(8*2**20) for bits in (8, 12, 24)])
    for m in [1, 8, 32, 64, 512, 2048]:
        for mode, calls, logical_rows, width, columns in [
                ('reuse', 1, 3*m, k, 3*n), ('six', 2, m, 3*k, n)]:
            padded = 32 * ((logical_rows + 31) // 32)
            if geometry:
                assert geometry(mode, m, k, n) == (padded, k, columns)
            work = calls * padded * width * columns / (m*k*n)
            scratch = calls * padded * columns * 4 / 2**20
            print(m, mode, 'calls', calls, 'rows, inner, columns', (padded, width, columns),
                  'work / MNK', work, 'FP32 MiB', scratch)
    print('B300 compute-only six / FP8', 6*(72/2)/108)
    print('batch 8 ideal reduction in submitted multiply-adds without token-row padding')
    for label, useful in [('nine', 24), ('six', 8)]:
        print(label, format((32 - useful)/32, '.0%'))


def split8(x, count):
    digits = []
    for _ in range(count - 1):
        high = (x + 4) // 8
        digits.append(x - 8*high)
        x = high
    digits.append(x)
    assert set(digits) <= VALUES
    return digits


def score_planes(q, k):
    a, b = split8(q, 3), split8(k, 2)
    qp = [x for x in a for _ in b]
    kp = b * 3
    qs, ks = [2, 2, 16, 16, 128, 128], [2, 16, 2, 16, 2, 16]
    return [u*v*(s*t//4) for u,v,s,t in zip(qp,kp,qs,ks,strict=True)]


def value_planes(m, v):
    a, b, c, d = split8(m, 4)
    u = max(i for i in DIGITS if i <= abs(v)) * (-1 if v < 0 else 1)
    w = v-u
    assert u in VALUES and w in (-1, 0, 1)
    # Two reduction planes for each of the four output blocks.
    return [(x*z, 8*y*z) for x,y in [(a,b), (c,d)] for z in [u,w]]


def check_attention():
    # Scores in the original units before and after doubling the key step.
    for step,gap,mass in [(1,15,724),(2,20,512)]:
        scores=[5*step*((x+step//2)//step) for x in (9,6)]
        assert scores[0]-scores[1]==gap
        assert (2*mass-1)**10 * 2**gap <= 4094**10 < (2*mass+1)**10 * 2**gap
    assert [32*8*128*(k+v)//8 for k,v in [(8,8),(6,4),(5,4)]]==[65536,40960,36864]
    peak = 0
    for q,k in itertools.product(range(-128, 128), range(-32, 32)):
        terms = score_planes(q,k)
        a,b = split8(q,3),split8(k,2)
        assert -4<=a[-1]<=4 and -4<=b[-1]<=4
        assert all(-4<=v<=3 for v in a[:-1]+b[:-1])
        assert terms == [8**(i+j)*a[i]*b[j] for i in range(3) for j in range(2)]
        assert sum(terms) == q*k
        peak = max(peak, sum(map(abs,terms)))
    bounds = [0]*4
    for m,v in itertools.product(range(2048), range(-8,8)):
        parts = value_planes(m,v)
        a,b,c,d = map(sum, parts)
        assert a+b+64*(c+d) == m*v
        bounds = [max(p,sum(map(abs,x))) for p,x in zip(bounds,parts,strict=True)]
    assert peak == 5904 and bounds == [288,36,288,36]
    limits = [peak*128] + [x*16384 for x in bounds]
    assert limits == [755712,4718592,589824,4718592,589824]
    assert max(limits) < 2**24 and (bounds[0]+bounds[1])*65*16384 < 2**31
    counterexample = -2047*(16383*8+7)
    assert counterexample == -268302337
    assert struct.unpack('f',struct.pack('f',counterexample))[0] != counterexample
    print('QK and PV scalar pairs checked',256*64,2048*16,'absolute bounds',limits)

    # Synthetic gains and vectors. Use exact integer comparisons for rounding.
    q = [45,37]
    assert [split8(x,3) for x in q] == [[-3,-2,1],[-3,-3,1]]
    keys = [[13,-5],[9,-1]]
    assert [split8(x,2) for x in keys[0]] == [[-3,2],[3,-1]]
    query_digits = list(zip(*(split8(x,3) for x in q)))
    key_digits = list(zip(*(split8(x,2) for x in keys[0])))
    assert [[sum(x*y for x,y in zip(a,b,strict=True)) for b in key_digits]
            for a in query_digits] == [[0,-3],[-3,-1],[0,1]]
    contributions = [[sum(xs) for xs in zip(*(score_planes(x,y)
                       for x,y in zip(q,key,strict=True)),strict=True)] for key in keys]
    assert contributions[0] == [0,-24,-24,-64,0,512]
    a0,a1,a2 = zip(*(split8(v,3) for v in q+[0]*126))
    b0,b1 = zip(*(split8(v,2) for v in keys[0]+[0]*126))
    q_long = [v*s for row,s in ((a0,1),(a0,1),(a1,8),(a1,8),(a2,64),(a2,64)) for v in row]
    k_long = [v*s for row,s in ((b0,1),(b1,8))*3 for v in row]
    assert len(q_long)==len(k_long)==768
    assert sum(i*j for i,j in zip(q_long,k_long,strict=True)) == 400
    scores = [0] + list(map(sum, contributions))
    assert scores == [0,400,368]
    idx = [min(768, ((max(scores)-s)*(1<<31)+(1<<32)) >> 33) for s in scores]
    assert idx == [100,0,8]
    # For L[i] = floor(2047 * 2**(-i/64) + 1/2), raise both
    # nonnegative sides of the half-unit inequalities to power 64.
    masses = [693,2047,1877]
    for i,m in zip(idx,masses,strict=True):
        assert (2*m-1)**64 * 2**i <= 4094**64 < (2*m+1)**64 * 2**i
    assert [split8(m,4) for m in masses[1:]] == [[-1,0,0,4],[-3,3,-3,4]]
    assert [(a+8*b,c+8*d) for a,b,c,d in (split8(m,4) for m in masses[1:])] == [(-1,32),(21,29)]
    terms = [list(map(sum, value_planes(m,v))) for m,v in zip(masses[1:],[7,-5],strict=True)]
    a,b,c,d = map(sum,zip(*terms,strict=True))
    assert [a,b,c,d] == [-90,-22,76,3]
    y = a+b+64*(c+d)
    assert y == 2047*7 - 1877*5 == 4944
    z = sum(masses)
    num, reciprocal = 16*y + masses[0]*16, (1<<31)//z
    inner = (num*reciprocal+(1<<22)) >> 23
    out = min(127, max(-127,(inner+128) >> 8))
    assert (z,num,reciprocal,inner,out) == (4617,90192,465125,5001,20)
    print('attention example',contributions,scores,masses,'weighted sum',y,'output',out)


PROJECTIONS = {(4096, 6144):'QKV', (4096, 4096):'Attention output',
               (4096, 28672):'MLP gate and up', (14336, 4096):'MLP down',
               (4096, 128256):'Vocabulary'}
SMALL = (1,3,8,24,32,48,63,64,96)
LARGE = (151,192,256,499,511,512,900,903,999,1023,1208,1535,1663,2048,3070,
         3992,4088,4500,4515,4605,4832,6140,6652,7200,7224,7675,7984,7992,
         8100,8127,8176,8184,8192,9664,16384)
VOCAB = (1,2,3,4,5,8,9,16,32,64)


def check_dispatch():
    with (HERE/'B300-shapes.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    shapes = {(int(r['M']),int(r['K']),int(r['N'])):r for r in rows}
    assert len(shapes) == len(rows) == 186
    for (k,n),label in PROJECTIONS.items():
        expected = VOCAB if label=='Vocabulary' else SMALL+LARGE
        assert tuple(sorted(m for m,a,b in shapes if (a,b)==(k,n))) == expected
        for m in expected:
            row = shapes[m,k,n]
            assert row['projection'] == label and float(row['six_best_median_us']) > 0
            if m <= 96:
                assert 0 < float(row['nine_best_median_us']) < float(row['six_best_median_us'])
                assert row['chosen_products'] == '9'
            else:
                assert row['nine_best_median_us'] == '' and row['chosen_products'] == '6'
    for products,total,observed in [('9',46,33),('6',140,96)]:
        subset = [r for r in rows if r['chosen_products']==products]
        assert (len(subset),sum(int(r['observed_in_http']) for r in subset)) == (total,observed)
        print(products,'products, registered',total,'observed',observed)
    row = shapes[96,4096,28672]
    assert [round(float(row[p+'_best_median_us']),2) for p in ('nine','six')] == [80.97,86.72]


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use Python without -O so the checks run.')
    table = check_arithmetic()
    check_attention()
    check_dispatch()
    assert table == runpy.run_path(str(KERNEL / 'digits504.py'))['planes']()
    check_sizes(runpy.run_path(str(KERNEL / 'protocol508.py'))['geometry'])
    print('Checked the released digit map, dispatch grid and attention examples.')
