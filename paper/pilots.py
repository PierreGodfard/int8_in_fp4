"""Derive the direct-call and isolated-operator tables independently of the HTTP panel."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parents[1] / 'results'
EARLY = ('fp4', 'pilot-attn', 'pilot-536')
LATE = ('pilot-536', 'pilot-537')
TASKS = ('P2', 'P3', 'P4')
CLOCKS = {'prefill_s':'Prefill', 'decode_s':'Decode', 'submit_s':'Submission', 'wall_s':'Whole call'}


def schedule():
    for pilot, tasks, arms, orders in [
        ('536', ('P2', 'P4'), EARLY, ('012','012','120','201','210','021','102')),
        ('537', ('P2', 'P4', 'P3'), LATE, ('01','01','10','01','10','01','10')),
    ]:
        visit = 0
        for task in tasks:
            for i, order in enumerate(orders):
                draw = (i-1)%3+1 if i else 0
                for j in order:
                    visit += 1
                    yield pilot,visit,task,i,draw,arms[int(j)]


def read_pilots(rows):
    """Fail on a missing, reordered or invalid call, even in the excluded warm-ups."""
    data = {}
    for r, expected in zip(rows, schedule(), strict=True):
        pilot,visit,task,i,draw,arm = expected
        assert (r['pilot'],int(r['visit']),r['task'],int(r['round']),int(r['draw']),r['engine']) == expected
        assert int(r['batch']) == 8
        assert int(r['fused_calls']) == (1024 if task=='P2' else 64) * {
            'fp4':0,'pilot-attn':0,'pilot-536':1,'pilot-537':2}[arm]
        assert bool(r['submit_s']) == (pilot=='537' and task=='P4')
        times = {k:float(r[k]) for k in CLOCKS if r[k]}
        assert all(isfinite(t) and t>0 for t in times.values())
        assert times['wall_s']+.002 >= times['prefill_s']+times['decode_s']+times.get('submit_s',0)
        if i:
            for k, v in times.items():
                data.setdefault((pilot,task,arm,k),[]).append(v)
    return data


def write_best():
    """Keep direct-engine calls separate from the HTTP results."""
    with (DATA/'pilot.csv').open() as f:
        d=read_pilots(csv.DictReader(f))
    with (DATA/'direct.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['task','batch','engine','calls','wall_s','prefill_s','decode_s',
                    'remainder_s','prefill_pct','decode_pct','remainder_pct'])
        for t in TASKS:
            def avg(arm,k):
                return mean(d['537',t,arm,k])
            winner=min(LATE,key=lambda arm:avg(arm,'wall_s'))
            wall,p,q=[avg(winner,k) for k in ('wall_s','prefill_s','decode_s')]
            parts=[p,q,wall-p-q]
            assert min(parts)>0
            w.writerow([t,8,winner,len(d['537',t,winner,'wall_s']),wall,*parts,
                        *(100*x/wall for x in parts)])


def operators(rows):
    """Two batches of seven measurements per variant. Use one median per order."""
    cases={'attention': (['w'+str(i) for i in range(8)]+
                         ['tail3','short','suffix8','mis4','aligned','single'],'row'),
           'projection': (['8192','7200','512'],'fused'),
           'decode': (['d8x15900','d8x16382','d8x2049','d8x4998','d1x12288','d32x12288'],'peak')}
    required={(op,c,i,v) for op,(labels,opt) in cases.items()
              for c,i,v in product(labels,range(2),('ref',opt))}
    data={}
    for r in rows:
        k=(r['operator'],r['case'],int(r['turn']),r['variant'])
        assert k in required
        required.remove(k)
        values=[float(r[f'ms{i}']) for i in range(1,8)]
        assert all(v>0 and isfinite(v) for v in values)
        data[k]=median(values)
    assert not required
    schedule=['w'+str(i) for i in range(7)]*2+['w7','tail3']
    for op,name,group in [
        ('attention','Attention, P2',schedule),
        ('attention','Attention, P3',['short']),
        ('attention','Attention, P4',['suffix8']),
        ('projection','QKV and O, 8,192 rows',['8192']),
        ('projection','QKV and O, 7,200 rows',['7200']),
        ('decode','Decode, 2,049 keys',['d8x2049']),
        ('decode','Decode, 4,998 keys',['d8x4998']),
        ('decode','Decode, 15,900 keys',['d8x15900']),
        ('decode','Decode, 16,382 keys',['d8x16382']),
    ]:
        x,y=[mean(sum(data[op,c,i,v] for c in group) for i in range(2)) for v in ('ref',cases[op][1])]
        yield name,x,y
