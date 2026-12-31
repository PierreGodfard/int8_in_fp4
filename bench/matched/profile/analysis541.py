"""Offline audit of one work 541 profile. Standard library only."""
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

SPAN=struct.Struct('<IIIIQ')


def check(ok,message):
    if not ok: raise ValueError(str(message))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kind(name):
    if name in ('@copy','@set'):return name[1:]
    if name.startswith('nvjet_sm') or ('cutlass' in name and 'gemm_block_scaled' in name):return 'vendor_gemm'
    if name in ('_head','_winner'):return name[1:]
    for tag in ('pack508','combine508','qkv_high','norm_high','gate_mulhi','singleton239',
                'tile_mass','pick_mass','pack_q','pack_k','pack_v','mass525','mass528','mass537',
                'values528','transpose524','finalize','lut525','make_lut'):
        if tag in name:return tag
    for tag in ('scores','parts','finish'):
        if 'd528'+str(len(tag))+tag in name or 'd501'+str(len(tag))+tag in name:return tag
    return 'other'


def operation(k):
    if k in ('vendor_gemm','copy','set'):return k
    if k in ('scores','parts'):return 'decode_dot_fused'
    if k in ('pack508','combine508'):return 'linear_pack_reconstruct'
    if k in ('qkv_high','gate_mulhi','norm_high'):return 'projection_consumers_norm'
    if k in ('pack_q','pack_k','values528','pack_v','transpose524'):return 'attention_pack'
    if k in ('mass525','mass528','mass537'):return 'attention_mass'
    if k in ('finalize','finish'):return 'attention_finalize'
    if k in ('head','winner','tile_mass','pick_mass'):return 'readout_select'
    return 'other'


def geometry(task):
    # Engine.prefill_span, prefill_chunk and WINDOW=512, including the final uneven group.
    if task=='P2':
        groups=[]
        for off in range(0,15871,2048):
            width=min(2048,15871-off)
            size=min(16,8192//width)
            for b in range(0,8,size):
                groups.append((min(8-b,size),width,off+width==15871))
        return geometry_for(groups,32)
    check(task=='P3','task')
    return geometry_for([(8,1,True)]*3999,0)


def geometry_for(groups,wide):
    slots=[]
    for _,_,has_head in groups:
        slots.extend(['qkv','o','gate_up','down']*32)
        if has_head:slots.append('head_sampler')
    return dict(slots=slots,wide=wide,layers=32*len(groups),groups=len(groups),
                heads=sum(x[2] for x in groups),windows=sum(n*8*32*((w+511)//512)
                for n,w,_ in groups) if wide else 0)


class Labels:
    """Match 32 consecutive transformer layers, then an optional readout."""
    def __init__(self,g):
        self.g=g
        self.wide=bool(g['wide'])
        self.comp='wide_setup' if self.wide else 'other'
        self.index=0
        self.count=Counter()
        self.vendor=0
        self.qk=False
        self.vendor_classes=Counter()

    def next(self,k):
        self.count[k]+=1
        if self.wide:
            if k!='norm_high':return 'wide_setup'
            check(self.count['pack508']==self.g['wide']*4,'unexpected wide projections')
            self.wide=False
            self.comp='other'
        if k=='pack508':
            target=self.g['slots'][self.index]
            self.index+=1
            if target=='o':check(self.comp=='core','missing attention')
            else:check(self.comp=='other',('unfinished projection',self.index,self.comp,target))
            self.comp=target
            self.vendor=0
        c=self.comp
        if k=='vendor_gemm':
            self.vendor+=1
            if c=='core':
                self.vendor_classes['qk' if self.qk else 'pv']+=1
            else:self.vendor_classes[c]+=1
        elif k=='pack_q':self.qk=True
        elif k in ('mass525','mass528','mass537'):self.qk=False
        elif k in ('norm_high','gate_mulhi','qkv_high','head'):
            if c=='other' and k=='norm_high':return c
            expected={'norm_high':('o','down'),'gate_mulhi':('gate_up',),'qkv_high':('qkv',),'head':('head_sampler',)}
            check(c in expected[k],('projection consumer',self.index,k,c))
            check(self.vendor>=1,('unrecognized GEMM',self.index,c))
            if k=='qkv_high':self.comp='core'
            elif k!='head':self.comp='other'
        elif k=='pick_mass' or (k=='winner' and self.g['wide']):
            check(c=='head_sampler',('head',self.index,k,c))
            self.comp='other'
        elif k in ('scores','parts','finish','finalize'):
            check(c=='core',('attention',k,c))
        return c

    def verify(self):
        g=self.g
        check(self.index==len(g['slots']) and self.comp=='other','incomplete layers')
        want=dict(pack508=len(g['slots'])+4*g['wide'],singleton239=g['wide'],
                  qkv_high=g['layers'],norm_high=g['groups']+2*g['layers'],
                  gate_mulhi=g['layers'],head=g['heads'],winner=g['heads'],
                  pack_q=g['windows'],finalize=g['windows'])
        for k in ('scores','parts','finish'):want[k]=0 if g['wide'] else g['layers']
        for k in ('pick_mass','tile_mass'):want[k]=0 if g['wide'] else g['heads']
        for k,v in want.items():check(self.count[k]==v,('launch count',k,self.count[k],v))
        check(sum(self.count[k] for k in ('mass525','mass528','mass537'))==g['windows'],'mass windows')
        for key in ('qk','pv'):
            check(self.vendor_classes[key]>=g['windows'],('GEMM recognition',key))


def rows(folder,trace):
    file=folder/'spans.bin.gz'
    symbols=folder/'symbols.tsv'
    check(sha(file)==trace['spans_sha'] and sha(symbols)==trace['symbols_sha'],'activity hashes')
    records=symbols.read_text().splitlines()
    n,t=map(int,records[0].split('\t'))
    names={int(i):name for i,name in (r.split('\t',1) for r in records[1:])}
    check(len(names)==len(records)-1 and n>0 and t>0,'header')
    with gzip.open(file,'rb') as f:data=f.read()
    check(len(data)==n*SPAN.size,'unaligned activity data')
    for dt,ns,stream,symbol,node in SPAN.iter_unpack(data):
        t+=dt
        yield t,t+ns,stream,names[symbol],node


def partition(totals,den):
    check(math.isclose(sum(totals.values()),den,rel_tol=1e-7),'nonadditive partition')
    return {k:dict(seconds=v/1e9,percent=100*v/den) for k,v in totals.most_common()}


def split_cluster(items):
    if len(items)==1:
        a,b=items[0][:2]
        yield items[0],b-a,b-a
        return
    # Endpoints may form contained intervals. Charge a duration to a kernel
    # only where its activity is the sole active interval. Keep start order
    # for layer assignment. The union term is charged once per cluster.
    events=[]
    for i,row in enumerate(items):
        a,b=row[:2]
        if b>a:events.extend(((a,1,i),(b,-1,i)))
    active=set()
    totals=[0]*len(items)
    union=0
    t=items[0][0]
    for at,sign,i in sorted(events):
        if len(active)==1:totals[next(iter(active))]+=at-t
        if active:union+=at-t
        if sign==1:active.add(i)
        else:active.remove(i)
        t=at
    for i,row in enumerate(items):
        yield row,totals[i],union if i==0 else 0


def exclusive(activities):
    pending=[]
    end=0
    for row in activities:
        a,b=row[:2]
        if pending:
            check(pending[-1][0]<=a,'unordered records')
            if end<=a:
                yield from split_cluster(pending)
                pending=[]
        pending.append(row)
        end=max(end,b)
    if pending:yield from split_cluster(pending)


def classify(activities,geom,den):
    labels=Labels(geom)
    components=Counter()
    operations=Counter()
    matrix=Counter()
    symbols=Counter()
    streams=Counter()
    graph=0
    union=total=0
    first=last=None
    cache={}
    for (a,b,stream,name,node),ns,unique in exclusive(activities):
        if first is None:first=a
        if last is None or b>last:last=b
        if name not in cache:
            k=kind(name)
            cache[name]=(k,operation(k))
        k,op=cache[name]
        c=labels.next(k)
        if k not in ('copy','set'):streams[stream]+=1
        if node:graph+=1
        components[c]+=ns
        operations[op]+=ns
        matrix[c+'/'+op]+=ns
        symbols[name]+=ns
        total+=ns
        union+=unique
    labels.verify()
    check(len(streams)==1,('expected one compute stream',streams))
    check(den>=union and last-first<=den*1.001,('activity/event mismatch',union,last-first,den))
    for counter in [components,operations,matrix]:
        counter['overlap']=union-total
        counter['uncovered']=den-union
    return dict(component=partition(components,den),operation=partition(operations,den),
                cross=partition(matrix,den),kernel_counts=labels.count,graph_kernel_records=graph,
                streams=streams,vendor_launches_excluding_wide=labels.vendor_classes,
                symbols_s={k:v/1e9 for k,v in symbols.most_common()},activity_span_s=(last-first)/1e9)


def marker_report(folder,trace,task):
    f=folder/'events.json'
    check(sha(f)==trace['events_sha'],'marker hash')
    windows=json.loads(f.read_bytes())
    pre=task=='P2'
    check([w['step'] for w in windows]==([0] if pre else [1+(2*i+1)*3999//24 for i in range(12)]),'marker indices')
    sums=Counter()
    measured=0
    labels={'QKV':'qkv','prefill_attention':'core','decode_attention':'core','O':'o',
            'gate_up':'gate_up','down':'down','other':'other_and_head'}
    for win in windows:
        measured+=win['event_s']
        n=geometry('P2')['layers']+32 if pre else 32
        check(len(win['spans'])==1+6*n,'event count')
        for i,(key,s) in enumerate(win['spans']):
            c=labels[key]
            if pre and i<=6*32:c='wide_setup'
            sums[c]+=s*1e9
    check(math.isclose(sum(sums.values())/1e9,measured,rel_tol=1e-5),'event times')
    return dict(component=partition(sums,sum(sums.values())),sample_s=measured,steps=[x['step'] for x in windows])


def report(folder):
    r=json.loads((folder/'record.json').read_bytes())
    task=r['task']
    trace=r['trace']
    key='prefill_s' if task=='P2' else 'decode_s'
    clean=r['clean'][key]
    check(r['batch']==8 and r['rep']==1 and r['trial']=='dev-498-v1','profile fixture')
    for field in ('input','output','receipt','seeds','clips','cache_digest'):
        check(trace[field]==r['clean'][field],field)
    if trace['collection']=='cupti':
        data=classify(rows(folder,trace),geometry(task),trace['event_s']*1e9)
    else:
        data=marker_report(folder,trace,task)
    data.update(task=task,arm=r['arm'],phase=key,method=trace['collection'],record_sha=sha(folder/'record.json'),
                clean_s=clean,traced_s=trace['event_s'],traced_to_clean=trace['event_s']/clean)
    (folder/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(task,r['arm'],trace['collection'],'traced/clean',round(data['traced_to_clean'],4))
    for k in ['component','operation']:
        if k in data:print(k,{i:round(item['percent'],3) for i,item in data[k].items()})
    return data


if __name__=='__main__':
    for arg in sys.argv[1:]:report(Path(arg))
