"""Rebuild Section 2.4 and Appendix L from confirmed HTTP batch times."""
from pathlib import Path
from statistics import mean
from math import isfinite
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from matched import read, save, check, emit, line, datum, TASKS, STOCK

HTTP=('P2','P3','P4')

def summarize(rows,control):
    expected={(x['task'],x['stage'],int(x['draw'])):x['input_sha256'] for x in control
              if x['task'] in HTTP and x['batch']=='8'}
    groups=defaultdict(list)
    for x in rows:
        t,a,i=x['task'],x['configuration'],int(x['draw'])
        stage,n=x['stage'],int(x['launch'])
        key=t,stage,a,n
        check(x['batch']=='8' and t in HTTP and a in (*STOCK,'native'),key)
        check(x['input_sha256']==expected.get((t,stage,i)),key)
        check(len(groups[key])==i and i<4,key)
        sec=float(x['elapsed_s'])
        check(isfinite(sec) and sec>0,key)
        if a=='native':
            srv,pr,de=(float(x[k+'_s']) for k in ('server','prefill','decode'))
            check(0<pr and 0<de and pr+de<=srv+.002 and srv<=sec,key)
        else:
            check(all(x[k+'_s']=='' for k in ('server','prefill','decode')),key)
        groups[key].append(sec)
    check(all(len(v)==4 for v in groups.values()),'incomplete visit')
    out=[]
    for t in HTTP:
        def timed(stage,a,i=0):
            check((t,stage,a,i) in groups,(t,stage,a,i))
            return groups[t,stage,a,i][1:]
        screen={a:mean(timed('screen',a)) for a in STOCK}
        finalists=sorted(STOCK,key=screen.get)[:2]
        native=timed('confirm','native')
        visits=[(t,'confirm',a,i) for i in (1,2) for a in STOCK[::1 if i==1 else -1] if a in finalists]
        check([k for k in groups if k[0]==t and k[1]=='confirm']==[(t,'confirm','native',0),*visits],t)
        means={a:mean(timed('confirm',a,1)+timed('confirm',a,2)) for a in finalists}
        best,other=sorted(finalists,key=means.get)
        result=dict(task=t,batch=8,vllm_setting=best,vllm_s=means[best],vllm_x=1,
                    native_s=mean(native),native_x=mean(native)/means[best],
                    other=other,other_s=means[other],other_x=means[other]/means[best])
        for name,arm in [('vllm',best),('other',other)]:
            for n in (1,2):result[f'{name}_{n}_s']=mean(timed('confirm',arm,n))
        out.append(result)
    check(len(groups)==24,'wrong visit count')
    return out

def pairs(records,b300):
    for b in records:
        t=b['task']
        a,=[z for z in b300 if z['task']==t and z['batch']=='8']
        yield TASKS[t][0],b,a

def overview(records,b300):
    def times(row,*arms):
        ref=float(row['vllm_s'])
        yield f'{ref:.2f}'
        for arm in arms:
            sec=float(row[arm+'_s'])
            yield r'\datum{%.2f}{%.2f}'%(sec,sec/ref)
    return [line(name,*times(b,'native'),*times(a,'native','fp4'))
            for name,b,a in pairs(records,b300)]

def table(records,b300):
    lines=[]
    for name,b,a in pairs(records,b300):
        if lines:lines.append(r'\addlinespace[3pt]')
        for gpu,r in [('B200',b),('B300',a)]:
            ref=float(r['vllm_s'])
            def seconds(name):
                v=float(r[name+'_s'])
                return datum(v,v/ref)
            lines.append(line(name if gpu=='B200' else '',gpu,r['vllm_setting'].capitalize(),
                              seconds('vllm'),seconds('native'),seconds('fp4') if gpu=='B300' else r'\missing'))
    return lines

if __name__=='__main__':
    data=summarize(read('b200-observations'),read('observations'))
    save('b200-matched',data)
    emit('b200-matched',table(data,read('matched')))
    emit('b200-overview',overview(data,read('matched')))
    for item in data:print(item)
