"""One service result per case. Direct calls never enter an HTTP ratio."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import math
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import pilots
sys.path.insert(0,str(HERE.parent/'bench'))
from reference import saved_calls
DATA=HERE.parent/'results'
OUT=HERE/'generated'
OUT.mkdir(exist_ok=True)
def emit(name,lines):
    (OUT/(name+'.tex')).write_text('\n'.join(lines)+'\n')

def row(*items):
    return ' & '.join(str(v) for v in items)+r' \\'

def cell(v,base):
    return r'\datum{%.4f}{%.2f}'%(v,v/base)

TASKS={'P1':'Short reply','P2':'Long prompt','P3':'Long generation',
       'P4':'Cached follow-up','C15872':'Cold first token'}

def label(t):
    return TASKS[t]+r' \textcolor{slate}{\scriptsize '+t+'}'

def reference_calls():
    """Pool all measured restarts of each eligible setting before selection."""
    with (DATA/'vllm.csv').open() as f:
        rows=list(csv.DictReader(f))
    times=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if r['state']!='saved':
            continue
        assert int(r['loaded'])>0 and int(r['written'])==int(r['warnings'])==0
        vals=[float(r[f'rep{i}_s']) for i in (1,2,3)]
        assert all(math.isfinite(x) and x>0 for x in vals)
        times[r['task'],int(r['batch'])][int(r['budget'])].extend(vals)
    calls={}
    for k,configs in times.items():
        budget=min(configs,key=lambda b:mean(configs[b]))
        # Detect changes to the documented scheduler settings and provenance.
        assert budget==32768
        calls[k]=configs[budget]
    assert calls==saved_calls(rows)
    assert {k:len(v) for k,v in calls.items()}=={('P2',8):9,('P2',32):9,('P3',8):6}
    return calls


def fastest(g):
    """Select by complete HTTP mean in the paired B300 panel."""
    return min(('fp4','previous'),key=g.__getitem__)


def restarted(db):
    calls=reference_calls()
    lines=[]
    with (DATA/'restart-comparison.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['task','mode','batch','gpu_series','engine','mean_s','reference_calls',
                    'restarted_vllm_s','vs_restarted_vllm','comparison'])
        for (t,b),values in sorted(calls.items()):
            mode='greedy' if t=='P2' else 'sample'
            ref=mean(values)
            cells=[]
            for s,arm in [('R','vllm'),('A','native'),('B',fastest(db['B',t,b,mode]))]:
                g={'vllm':ref} if s=='R' else db[s,t,b,mode]
                if arm not in g:
                    cells.append(r'\missing')
                    continue
                w.writerow([t,mode,b,s,arm,g[arm],len(values),ref,g[arm]/ref,
                            'reference' if s=='R' else 'cross-device'])
                cells.append(cell(g[arm],ref))
            p,o=db['B',t,b,mode]['length']
            lines.append(row(label(t),f'{p:,}',f'{o:,}',b,*cells))
            print('cross-device',t,b,*cells)
    emit('restarted',lines)

def quality():
    with (DATA/'quality.csv').open() as f:
        models={r['model']:r for r in csv.DictReader(f)}
    with (DATA/'quality-books.csv').open() as f:
        books=list(csv.DictReader(f))
    stats=json.loads((DATA/'quality-stats.json').read_text())
    rows=[]
    for arm,name in [('BF16','BF16 reference'),('FP8','FP8 with FlashInfer'),
                     ('integer',r'\textbf{Frozen integer model}')]:
        x=models[arm]
        loss=float(x['nll_nats_per_target'])
        n,c=int(x['all_questions']),int(x['correct_all'])
        assert math.isclose(loss,mean(float(r[arm]) for r in books))
        rows.append(row(name,f'{loss:.5f}',f"{float(x['kl_nats_per_complete_question']):.5f}",
                        f'{c:,} / {n:,}',f'{100*c/n:.2f}'+r'\%'))
    emit('quality',rows)
    rows=[]
    widths=json.loads((DATA/'key-widths.json').read_text())['earlier']
    for key in ('early_K5V4','early_K6V4'):
        x=widths[key]
        kib=32*8*128*(x['key_bits']+x['value_bits'])//8//1024
        loss=mean(float(r[key]) for r in books)
        upper=stats['loss_upper95_vs_fp8'][key]
        accuracy=100*x['correct_all']/x['all_questions']
        rows.append(row(f"{x['key_bits']} bits",kib,f'{loss:.5f}',
                        f"{x['kl_nats_per_complete_question']:.5f}",f'{accuracy:.2f}'+r'\%',
                        f'$ {upper:+.6f} $',f"$ {x['kl_minus_fp8_upper95']:+.6f} $"))
    emit('keywidth',rows)

def cases():
    groups=defaultdict(dict)
    with (DATA/'http.csv').open() as f:
        for r in csv.DictReader(f):
            s,t,b,m=r['series'],r['task'],int(r['batch']),r['mode']
            key=(s,t,b,m)
            assert r['gpu']==('B200' if s=='C' else 'B300') and m in ('sample','greedy')
            item=groups[key]
            if 'length' in item: assert item['length']==(int(r['prompt']),int(r['reply']))
            item['length']=(int(r['prompt']),int(r['reply']))
            engine=r['engine']
            assert engine not in item
            reps=[float(r['rep%d_s'%j]) for j in [1,2,3]]
            assert all(math.isfinite(x) and x>0 for x in reps)
            item[engine]=mean(reps)
    grids=[{k[1:]:v['length'] for k,v in groups.items() if k[0]==s} for s in 'ABC']
    assert grids[0]==grids[1]==grids[2] and len(grids[0])==26
    for (s,t,b,m),g in groups.items():
        assert {'previous','vllm'}<=g.keys()
        if s=='B':assert g.keys()=={'length','previous','vllm','fp4'}
        else:assert (b!=8 or 'native' in g) and 'fp4' not in g
    return groups

def order(k):
    s,t,b,m=k
    return ['P1','P2','P3','P4','C512','C15872','W1','W2','W3','W4','W5','W6','W7'].index(t),m,b

def print_results():
    db=cases()
    refs={(t,b,'greedy' if t=='P2' else 'sample'):mean(v)
          for (t,b),v in reference_calls().items()}
    cols=dict(A=['vllm','native','previous','mixed'],B=['vllm','previous','fp4'],
              C=['vllm','native','previous','mixed'])
    with (DATA/'means.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['series','gpu','task','mode','batch','engine','mean_s',
                         'restarted_vllm_s','vs_restarted_vllm'])
        for (series,task,batch,mode),g in sorted(db.items(),key=lambda p:(p[0][0],order(p[0]))):
            for arm in cols[series]:
                if arm in g:
                    ref=refs.get((task,batch,mode)) if series in ('A','B') and arm!='vllm' else None
                    writer.writerow([series,'B200' if series=='C' else 'B300',task,mode,batch,
                                     arm,g[arm],ref,g[arm]/ref if ref else None])
    legend=[]
    for key in sorted([k for k in db if k[0]=='B' and k[2]==8],key=order):
        g=db[key]
        legend.append(row(key[1],key[3][0].upper(),*g['length']))
    emit('workloads',legend)
    return db


def read_phases():
    """Each clock must come from the same repetition as the candidate wall time."""
    observations={}
    with (DATA/'http.csv').open() as f:
        for r in csv.DictReader(f):
            s,t,m,e=r['series'],r['task'],r['mode'],r['engine']
            if (s,e) not in [('A','native'),('B','fp4'),('B','previous')]:
                continue
            for i in (1,2,3):
                k=s,t,int(r['batch']),m,e,i
                assert k not in observations
                observations[k]=float(r[f'rep{i}_s'])
    phases=defaultdict(list)
    with (DATA/'http-phases.csv').open() as f:
        for r in csv.DictReader(f):
            k=r['series'],r['task'],int(r['batch']),r['mode'],r['engine']
            wall,server,p,q=[float(r[name]) for name in
                             ('http_s','server_s','prefill_s','decode_event_s')]
            assert observations.pop((*k,int(r['rep'])))==wall
            assert wall>server>p+q and p>0 and q>=0
            # One-token replies do no decode work. Empty event overhead stays outside.
            if k[1] in ('C512','C15872'):
                q=0.0
            phases[k].append((wall,server,p,q))
    assert not observations
    return phases


def split(observations):
    assert len(observations)==3
    wall,server,p,q=map(mean,zip(*observations,strict=True))
    return dict(http_s=wall,prefill_s=p,decode_s=q,other_s=wall-p-q,
                handler_other_s=server-p-q,outside_handler_s=wall-server,
                prefill_pct=100*p/wall,decode_pct=100*q/wall,other_pct=100*(wall-p-q)/wall)


def selected(db):
    """Totals, shares and ratios have a single source of truth."""
    refs=reference_calls()
    traces=read_phases()
    table,detail,bars,records=[],[],[],[]
    for k in sorted((k for k in db if k[0]=='B'),key=order):
        _,t,b,m=k
        g=db[k]
        win=fastest(g)
        hit=refs.get((t,b),[])
        base=mean(hit) if hit else None
        if hit:
            assert m==('greedy' if t=='P2' else 'sample')
        rec=dict(task=t,mode=m,batch=b,prompt=g['length'][0],reply=g['length'][1],
                 fp4_build=win,vllm_calls=len(hit),vllm_s=base)
        if (b==1 and t!='P1') or (t=='W1' and m=='greedy'):
            table.append(r'\addlinespace[3pt]')
        def total(x):
            if x is None:
                return r'\secondsOnly{\missing}'
            return cell(x,base) if base else r'\secondsOnly{%.4f}'%x
        cells=[t,m[0].upper(),b,total(base)]
        for s,e,arm in [('A','native','native'),('B',win,'fp4')]:
            if e not in db[s,t,b,m]:
                assert arm=='native'
                cells.append(total(None))
                continue
            d=split(traces[s,t,b,m,e])
            assert d['http_s']==db[s,t,b,m][e]
            rec.update({arm+'_'+key:x for key,x in d.items()})
            rec[arm+'_vs_vllm']=d['http_s']/base if base else None
            cells.append(total(d['http_s']))
            if (t,b) in [('P2',8),('P2',32),('P3',8),('P4',8)]:
                detail.append(row(t,b,'INT8' if arm=='native' else 'FP4',
                    *(f"{d[key+'_s']:.4f}" for key in ('prefill','decode')),
                    *(f"{1000*d[key+'_s']:.1f}" for key in ('handler_other','outside_handler')),
                    total(d['http_s'])))
                if arm=='fp4':
                    bars.append(r'\phasebar{%s}{%d}{%d}{%.7f}{%.7f}{%.1f}{%.1f}{%.1f}'%
                        (t,b,-len(bars),d['prefill_pct'],d['decode_pct'],
                         d['prefill_pct'],d['decode_pct'],d['other_pct']))
        table.append(row(*cells,*(f"{rec['fp4_'+a+'_s']:.4f}" for a in ('prefill','decode')),
                         f"{rec['fp4_other_pct']:.2f}"+r'\%'))
        records.append(rec)
    assert len(records)==26 and len(bars)==4 and len(detail)==7
    with (DATA/'selected.csv').open('w',newline='') as f:
        keys=list(records[0])
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    emit('selected',table)
    emit('breakdown',detail)
    emit('shares',bars)
    print('Cases',len(records),'restarted',sum(bool(r['vllm_calls']) for r in records),
          'native',sum('native_http_s' in r for r in records))
    print('Different FP4 route',[(r['task'],r['mode'],r['batch']) for r in records if r['fp4_build']!='fp4'])


def b200_rows(db):
    """One paired HTTP ratio per B200 and workload. Never pool different cards."""
    records={}
    inputs={}
    with (DATA/'b200-http.csv').open() as f:
        for r in csv.DictReader(f):
            card,t,arm,draw=int(r['card']),r['task'],r['engine'],int(r['draw'])
            key=card,t,arm,draw
            value=float(r['elapsed_s'])
            assert r['batch']=='8' and key not in records and math.isfinite(value) and value>0
            digest=r['input_sha256']
            assert len(bytes.fromhex(digest))==32 and inputs.setdefault((t,draw),digest)==digest
            records[key]=value
    assert len(records)==72 and len(set(inputs.values()))==12
    lines=[]
    for t in ('P2','P3','P4'):
        if lines:
            lines.append(r'\addlinespace[3pt]')
        mode='greedy' if t=='P2' else 'sample'
        for card in (1,2,3):
            means=[]
            for arm in ('vllm','native'):
                calls=[records[card,t,arm,i] for i in range(4)]
                means.append(mean(calls[1:]))
                if card==3:
                    assert means[-1]==db['C',t,8,mode][arm]
            base,native=means
            lines.append(row(TASKS[t] if card==1 else '',card,cell(base,base),cell(native,base),
                             f'{min(calls[1:]):.3f}--{max(calls[1:]):.3f}'))
    return lines


def decode_trace():
    lines=[]
    with (DATA/'decode-trace.csv').open() as f:
        for r in csv.DictReader(f):
            assert int(r['batch'])==8
            vals=[float(r[k]) for k in ('score_us','mass_value_us','finish_us')]
            assert all(math.isfinite(x) and x>0 for x in vals)
            lines.append(row(f"{int(r['ordinary_keys']):,}",
                *(r'%.3f \enspace {\color{teal}%.1f\%%}'%(x,100*x/sum(vals)) for x in vals),
                f'{sum(vals):.3f}'))
    assert len(lines)==2
    emit('trace',lines)


if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    db=print_results()
    emit("b200",b200_rows(db))
    restarted(db)
    selected(db)
    decode_trace()
    pilots.write_best()
    quality()
