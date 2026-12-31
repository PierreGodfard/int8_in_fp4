"""Recompute the single-device comparison from all warm and measured batches.

All timing estimates in the headline table use the confirmation launches.
The selection of the faster of two vLLM finalists uses those same launches.
"""
from collections import defaultdict
from pathlib import Path
import csv
import math
import re
from statistics import mean

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'results'
GEN=HERE/'generated'
FP=('fp4','pilot-537')
STOCK=('standard','compact','wide')
NATIVE='native'
TASKS={'P2':('Long prompt',15872,512),'P3':('Long generation',1000,4000),
       'P4':('Cached follow-up',15900,250),'C16384':('Cold prefill',16384,0)}
CASES=[(t,b) for t in TASKS for b in ((1,8) if t=='C16384' else (8,32))]


def read(name):
    with (DATA/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def check(ok,key):
    if not ok:
        raise ValueError(f'Invalid timing evidence for {key}')


def save(name,rows):
    with (DATA/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def reduce_calls(rows):
    groups=defaultdict(dict)
    prompts={}
    for row in rows:
        t=row['task']
        b=int(row['batch'])
        stage=row['stage']
        conf=stage=='confirm'
        arm=row['configuration']
        launch=int(row['launch'])
        draw=int(row['draw'])
        key=t,b,stage,arm,launch
        check((t,b) in CASES and stage in ('confirm','screen'),key)
        check(arm in (*STOCK,*FP,NATIVE) and draw in range(4),key)
        check(launch in ((1,2) if conf and arm!=NATIVE else (0,)),key)
        d=t,b,stage,draw
        identity=row['input_sha256']
        check(re.fullmatch('[a-f0-9]{64}',identity) and prompts.setdefault(d,identity)==identity,d)
        check(draw not in groups[key],key)
        total=float(row['elapsed_s'])
        check(0<total<math.inf,key)
        fields=('server_s','prefill_s','decode_s')
        if t=='C16384':
            check(not any(row[k] for k in fields) and 0<float(row['worker_event_s'])<=total+.002,key)
        else:
            check(not row['worker_event_s'],key)
            if arm in STOCK:
                check(not any(row[k] for k in fields),key)
            else:
                server,p,q=(float(row[k]) for k in fields)
                check(0<p and 0<q and p+q<=server+.002 and 0<server<=total,key)
        groups[key][draw]=row
    for key,calls in groups.items():
        check(set(calls)==set(range(4)),key)
    summaries=[]
    orders=[]
    phases=[]
    for t,b in CASES:
        key=t,b
        cold=t=='C16384'
        for stage in ('screen','confirm'):
            check(len({prompts[t,b,stage,i] for i in range(4)})==4,key)
        check(all(prompts[t,b,'screen',i]!=prompts[t,b,'confirm',i] for i in range(4)),key)
        def calls(stage,arm,turn=0):
            visit=groups[t,b,stage,arm,turn]
            return [visit[i] for i in (1,2,3)]
        def avg(samples,col='elapsed_s'):
            return mean(float(s[col]) for s in samples)

        test=(*FP,*STOCK,NATIVE) if cold else (*FP,*STOCK)
        screen={a:avg(calls('screen',a)) for a in test}
        f=min(FP,key=screen.get)
        pair=sorted(STOCK,key=screen.get)[:2]
        finalists=(f,*pair)
        expected={('screen',a,0) for a in test}|{('confirm',NATIVE,0)}
        expected.update(('confirm',a,n) for a in finalists for n in (1,2))
        check({g[2:] for g in groups if g[:2]==key}==expected,key)
        samples={a:calls('confirm',a,1)+calls('confirm',a,2) for a in finalists}
        samples[NATIVE]=calls('confirm',NATIVE)
        means={a:avg(c) for a,c in samples.items()}
        v,other=sorted(pair,key=means.get)
        ref=means[v]
        _,p,o=TASKS[t]
        summaries.append(dict(task=t,batch=b,input=p,output=o,clock='worker' if cold else 'HTTP',
                        vllm_setting=v,fp4_build=f,vllm_s=ref,native_s=means[NATIVE],fp4_s=means[f],
                        vllm_x=1,native_x=means[NATIVE]/ref,fp4_x=means[f]/ref,
                        native_over_fp4=means[NATIVE]/means[f]))
        entry=dict(task=t,batch=b,vllm=v,other=other,vllm_s=ref,other_s=means[other],
                   other_over_vllm=means[other]/ref)
        for i in (1,2):
            a,c=[avg(calls('confirm',k,i)) for k in (v,f)]
            entry.update({f'vllm_{i}_s':a,f'fp4_{i}_s':c,f'fp4_{i}_x':c/a})
        orders.append(entry)
        if not cold:
            for engine,arm in [('INT8',NATIVE),('FP4',f)]:
                s=samples[arm]
                wall,server,pr,de=(avg(s,k) for k in ('elapsed_s','server_s','prefill_s','decode_s'))
                phases.append(dict(task=t,batch=b,engine=engine,http_s=wall,prefill_s=pr,
                    decode_s=de,handler_other_s=server-pr-de,outside_handler_s=wall-server,
                    prefill_pct=100*pr/wall,decode_pct=100*de/wall,other_pct=100*(wall-pr-de)/wall))
    return summaries,orders,phases


def line(*items):
    return ' & '.join(str(v) for v in items)+r' \\'

def emit(name,items):
    GEN.mkdir(exist_ok=True)
    (GEN/(name+'.tex')).write_text('\n'.join(items)+'\n')

def datum(sec,ratio):
    return r'\datum{%.4f}{%.2f}'%(sec,ratio)


def headline(results,orders,phases):
    groups=defaultdict(list)
    order=[]
    detail=[]
    bars=[]
    for item,entry in zip(results,orders,strict=True):
        t=item['task']
        b=item['batch']
        cold=t=='C16384'
        name,p,o=TASKS[t]
        if b==(1 if cold else 8):
            if t not in ('P2','C16384'):
                groups['HTTP'].append(r'\addlinespace[2pt]')
            label=name+(r' {\scriptsize\color{slate}'+t+'}' if not cold else '')
            lengths=f'{p:,}',f'{o:,}'
        else:
            label=''
            lengths='',''
        groups[item['clock']].append(line(label,*lengths,b,
                 *(datum(item[a+'_s'],item[a+'_x']) for a in ('vllm','native','fp4'))))
        order.append(line('Cold' if cold else t,b,entry['vllm'].capitalize(),
                          '%.4f'%entry['vllm_s'],entry['other'].capitalize(),
                          '%.4f'%entry['other_s'],*(r'$%.3f\times$'%entry['fp4_%d_x'%i] for i in (1,2))))
        check(math.isclose(item['fp4_x'],item['fp4_s']/entry['vllm_s']),t)
        print(t,b,*(datum(item[a+'_s'],item[a+'_x']) for a in ('vllm','native','fp4')),
              'speedup %.3f'%item['native_over_fp4'])
    for rec in phases:
        t,b=rec['task'],rec['batch']
        base=results[CASES.index((t,b))]['vllm_s']
        fp=rec['engine']=='FP4'
        if not fp and detail:detail.append(r'\addlinespace[1pt]')
        detail.append(line(t if not fp else '',b if not fp else '',rec['engine'],
                   *(f"{rec[k+'_s']:.4f}" for k in ('prefill','decode')),
                   *(f"{1000*rec[k+'_s']:.1f}" for k in ('handler_other','outside_handler')),
                   datum(rec['http_s'],rec['http_s']/base)))
        if fp:
            bars.append(r'\phasebar{%s}{%d}{%d}{%.7f}{%.7f}{%.1f}{%.1f}{%.1f}'%
                        (t,b,-len(bars),rec['prefill_pct'],rec['decode_pct'],
                         rec['prefill_pct'],rec['decode_pct'],rec['other_pct']))
    emit('http-matched',groups['HTTP'])
    emit('cold-matched',groups['worker'])
    emit('orders',order)
    emit('matched-phases',detail)
    emit('matched-bars',bars)


def profiles():
    times=defaultdict(dict)
    denoms={}
    for r in read('profiles'):
        t=r['task']
        check(r['method']=='cupti' and r['batch']=='8' and t in ('P2','P3'),t)
        pair=float(r['traced_s']),float(r['clean_s'])
        check(denoms.setdefault(t,pair)==pair,t)
        d=times[t,r['axis']]
        name=r['category']
        sec=float(r['seconds'])
        check(name not in d and 0<=sec<=pair[0] and math.isclose(float(r['percent']),100*sec/pair[0]),name)
        d[name]=sec
    for t,(traced,clean) in denoms.items():
        print(t,'traced %.4f clean %.4f perturbation %+.2f%%'%(traced,clean,100*(traced/clean-1)))

    def table(axis,definitions):
        rows=[]
        for title,categories in definitions:
            cells=[]
            for t in ['P2','P3']:
                d=times[t,axis]
                den=denoms[t][0]
                check(math.isclose(sum(d.values()),den),t)
                v=sum(d.get(k,0) for k in categories)
                cells.extend([f'{v:.4f}',r'%.1f\%%'%(100*v/den)])
            rows.append(line(title,*cells))
            print(title,*cells)
        keys=[k for _,ks in definitions for k in ks]
        check(len(keys)==len(set(keys)) and set(keys)==set(times['P2',axis])|set(times['P3',axis]),axis)
        emit('profile-'+axis,rows)

    table('component',[
        ('Attention core',['core']),
        ('QKV and output projections',['qkv','o']),
        ('MLP gate, up and down',['gate_up','down']),
        ('Vocabulary head and selection',['head_sampler']),
        ('First position and other work',['wide_setup','other']),
        ('Overlap and uncovered time',['overlap','uncovered'])])
    table('operation',[
        ('Library matrix multiplications',['vendor_gemm']),
        ('Fused decode attention products',['decode_dot_fused']),
        ('Prefill score to integer weight',['attention_mass']),
        ('Attention packing and finalization',['attention_pack','attention_finalize']),
        ('Linear packing and reconstruction',['linear_pack_reconstruct']),
        ('Projection consumers and normalization',['projection_consumers_norm']),
        ('Other kernels and copies',['readout_select','other','copy']),
        ('Overlap and uncovered time',['overlap','uncovered'])])
    bars=[]
    for t in ('P2','P3'):
        d=times[t,'component']
        ratios=[100*sum(d[k] for k in cols)/denoms[t][0]
                for cols in [('core',),('qkv','o'),('gate_up','down')]]
        ratios.append(100-sum(ratios))
        print(t,'attention total %.2f%%'%sum(ratios[:2]),'rest %.2f%%'%ratios[-1])
        bars.append(r'\componentbar{%s}{%d}'%('Prefill' if t=='P2' else 'Decode',0 if t=='P2' else -1)+
                    ''.join('{%.6f}'%x for x in ratios))
    emit('components',bars)


def main():
    rows=read('observations')
    results,orders,phases=reduce_calls(rows)
    for name,data in [('matched',results),('orders',orders),('phases',phases)]:
        save(name,data)
    headline(results,orders,phases)
    profiles()

if __name__=='__main__':
    main()
