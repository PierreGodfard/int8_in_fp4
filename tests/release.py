"""Offline consistency checks for the release, using only the standard library."""
import ast
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
from statistics import mean
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'bench'),str(ROOT/'paper')]
import prepare
import client
import panel
import run
import sensitivity
import tables

def read_csv(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))

def sources():
    for directory in ('src','tests','bench','scripts','paper','calibration','quantization'):
        for p in (ROOT/directory).rglob('*.py'):
            ast.parse(p.read_text(),filename=str(p))
    with TemporaryDirectory() as tmp:
        for name in prepare.ENGINES:
            d=Path(tmp)/name
            prepare.prepare(name,d,None,None)
            data=json.loads((d/'variant517.json').read_text())
            for file,digest in data['files'].items():
                assert prepare.digest(d/file)==digest
            for a in ('fixed.py','cached.py'):
                assert prepare.digest(d/a)==prepare.digest(ROOT/'bench'/a)
            raw=(d/'mass-a.u32le').read_bytes()
            assert sha256(raw).hexdigest()=='25852ac7cc83ba57701d1bc7d46c9197d14aa4af240a34d7313819c023908a28'
            tab=struct.unpack('<73729I',raw)
            assert tab[0]==2**24 and tab[-1]==0 and all(a>=b for a,b in zip(tab,tab[1:]))
    c=ROOT/'calibration'
    proto=runpy.run_path(str(c/'protocol508.py'))
    for f in proto['RUNTIME']:
        assert (c/f).read_bytes()==(ROOT/'src/fp4/kernel'/f).read_bytes()
    registry=json.loads((c/'served-shapes.json').read_text())
    assert proto['digest'](registry)==proto['SHAPES_SHA']
    assert len(registry)==186 and set(map(tuple,registry))=={
        tuple(int(x[k]) for k in ('M','K','N')) for x in read_csv('tests/B300-shapes.csv')}
    print('Materialized all engine trees. Verified sampling table, runtime sources and shape registry.')

def workloads():
    expected={}
    assert len(run.GROUPS)==11
    for group in run.GROUPS:
        args=SimpleNamespace(model='/stock',tree=Path('/candidate'),stream='/stream.npy',side='stock')
        cmd,_,stock=run.configure(group,args)
        assert cmd[:3]==['vllm','serve','/stock']
        assert group['model']=='42d9515ebd69eea3a87351d079c671c3c5ff0a31'
        flags=cmd[3:]
        args.side='candidate'
        _,settings,exact=run.configure(group,args)
        assert len(stock)==len(exact)==len(group['clients'])
        for c in group['clients']:
            name=c[0]
            p,o,modes=(15900,250,(1,)) if name=='P4' else client.FIXED[name]
            assert settings['SHAPE302']==f'{p},{o}'
            assert str(p+o)==flags[flags.index('--max-model-len')+1]
            assert ('--enable-prefix-caching' in flags)==(name=='P4')
            assert flags[flags.index('--max-num-batched-tokens')+1]=='32768'
            for m in modes:
                for level in c[4:]:
                    expected[name,int(level),'sample' if m else 'greedy']=(p,o)
    assert len(expected)==26 and len(panel.order())==33
    for script,argv,visits in [
        ('panel.py',['--fp4','/a','--previous','/b','--model','/stock'],33),
        ('panel.py',['--fp4','/a','--native','/n','--model','/stock','--restart-stock'],44),
        ('run.py',['candidate','all','--tree','/t'],11),
        ('run.py',['stock','all','--model','/stock'],11),
        ('sensitivity.py',['--model','/stock'],len(sensitivity.SCHEDULE))]:
        dry=[sys.executable,'-IB',str(ROOT/'bench'/script),*argv,'--dry-run',
             '--output','/dry-output','--stream','/dry-input']
        lines=subprocess.check_output(dry,text=True).splitlines()
        assert sum('client.py' not in x for x in lines)==visits
        if '--restart-stock' in argv:
            stock=[x for x in lines if x.startswith('vllm serve')]
            assert len(stock)==22 and stock[::2]==stock[1::2]
            assert all('--max-num-batched-tokens 32768' in x for x in stock)
            assert sum('/n/' in x for x in lines)==11 and not any('/b/' in x for x in lines)
    print('Validated launch arguments and all workload groups.')
    return expected

def data(expected):
    db=tables.cases()
    assert tables.b200_rows(db)==(ROOT/"paper/generated/b200.tex").read_text().splitlines()
    assert all(expected[k[1:]]==g['length'] for k,g in db.items())
    raw=read_csv('results/http.csv')
    derived=read_csv('results/means.csv')
    assert len(raw)==len(derived)==230
    controls=read_csv('results/vllm.csv')
    refs={}
    for r in controls:
        if r['state']=='saved' and r['budget']=='32768':
            refs.setdefault((r['task'],r['batch']),[]).extend(float(r[f'rep{i}_s']) for i in (1,2,3))
    refs={k:mean(t) for k,t in refs.items()}
    keys=set()
    for r in derived:
        k=r['series'],r['task'],int(r['batch']),r['mode']
        key=k,r['engine']
        assert key not in keys
        keys.add(key)
        g=db[k]
        assert float(r['mean_s'])==g[r['engine']]
        ref=refs.get((r['task'],r['batch']))
        if r['gpu']=='B300' and r['engine']!='vllm' and ref:
            assert r['mode']==('sample' if r['task']=='P3' else 'greedy')
            assert float(r['restarted_vllm_s'])==ref
            assert float(r['vs_restarted_vllm'])==g[r['engine']]/ref
        else:
            assert r['vs_restarted_vllm']==r['restarted_vllm_s']==''
    assert len(read_csv('results/earlier.csv'))==21
    required=set()
    for i,(t,budget,saved) in enumerate(sensitivity.SCHEDULE,1):
        for batch in ([8,32] if t=='P2' else [8]):
            required.add((i,t,batch,budget,'saved' if saved else 'fresh'))
    for r in controls:
        required.remove((int(r['visit']),r['task'],int(r['batch']),int(r['budget']),r['state']))
        assert (int(r['loaded'])>0)==(r['state']=='saved')
        assert (int(r['written'])>0)==(r['state']=='fresh')
        times=[float(r['rep%d_s'%j]) for j in (1,2,3)]
        assert all(t>0 for t in times) and math.isfinite(mean(times))
        ref=refs[r['task'],r['batch']]
        assert float(r['mean_s'])==mean(times)
        assert float(r['stock_s'])==ref and float(r['vs_vllm'])==mean(times)/ref
    assert not required
    print('Matched result grids, recomputed all means and multipliers, and checked stock visits.')


def cross_device():
    raw=read_csv('results/http.csv')
    stock=read_csv('results/vllm.csv')
    summary=read_csv('results/restart-comparison.csv')
    def reps(r):
        return [float(r[f'rep{i}_s']) for i in (1,2,3)]
    seen=set()
    for t,b,n in [('P2','8',9),('P2','32',9),('P3','8',6)]:
        visits=[r for r in stock if (r['task'],r['batch'],r['state'],r['budget'])==
                (t,b,'saved','32768')]
        assert len(visits)*3==n and all(r['loaded']=='92' for r in visits)
        ref=mean(x for v in visits for x in reps(v))
        for s,arm in [('A','native'),('B','fp4'),('R','vllm')]:
            if arm=='native' and b=='32':
                continue
            key=t,b,s,arm
            row,=[r for r in summary if (r['task'],r['batch'],r['gpu_series'],r['engine'])==key]
            seen.add(key)
            assert int(row['reference_calls'])==n
            assert row['mode']==('greedy' if t=='P2' else 'sample')
            assert float(row['restarted_vllm_s'])==ref
            if s=='R':
                assert row['comparison']=='reference'
                value=ref
            else:
                assert row['comparison']=='cross-device'
                orig,=[r for r in raw if (r['task'],r['batch'],r['series'],r['engine'])==key]
                value=mean(reps(orig))
            assert float(row['mean_s'])==value and float(row['vs_restarted_vllm'])==value/ref
    assert len(summary)==len(seen)
    print('Checked the cross-device comparison from all eligible timed calls.')

def pilots():
    raw=read_csv('results/pilot.csv')
    assert len(raw)==84
    tables.pilots.read_pilots(raw)
    for changed in (raw[:-1],raw[1:]+raw[:1],
                    [dict(r,draw='2') if r['visit']=='3' else r for r in raw],
                    [dict(r,wall_s='nan') if r['visit']=='1' else r for r in raw]):
        try:
            tables.pilots.read_pilots(changed)
        except (AssertionError,ValueError):
            continue
        raise AssertionError('Accepted changed pilot history')

    best=read_csv('results/direct.csv')
    assert len(best)==3 and {r['task'] for r in best}=={'P2','P3','P4'}
    for r in best:
        arms={}
        for engine in ('pilot-536','pilot-537'):
            samples=[x for x in raw if x['pilot']=='537' and x['task']==r['task']
                     and x['draw']!='0' and x['engine']==engine]
            assert [x['draw'] for x in samples]==list('123123')
            arms[engine]=[mean(float(x[k+'_s']) for x in samples) for k in ('wall','prefill','decode')]
        assert r['calls']=='6' and r['batch']=='8' and r['engine']==min(arms,key=lambda a:arms[a][0])
        wall,p,d=arms[r['engine']]
        assert float(r['wall_s'])==wall
        for k,x in zip(('prefill','decode','remainder'),(p,d,wall-p-d),strict=True):
            assert float(r[k+'_s'])==x and math.isclose(float(r[k+'_pct']),100*x/wall)
        assert not any('http' in k or 'vllm' in k for k in r)
    operators=read_csv('results/pilot-operators.csv')
    assert len(list(tables.pilots.operators(operators)))==9
    print('Verified pilot schedules, direct-call means and operator sample grids.')

def selected_results():
    from collections import defaultdict
    by_case=defaultdict(dict)
    for r in read_csv('results/http.csv'):
        if (r['series'],r['engine']) in [('B','previous'),('B','fp4'),('A','native')]:
            key=r['task'],r['batch'],r['mode']
            by_case[key][r['engine']]=[float(r[f'rep{i}_s']) for i in (1,2,3)]
    ref=defaultdict(lambda:defaultdict(list))
    for r in read_csv('results/vllm.csv'):
        if r['state']=='saved':
            assert int(r['loaded'])>0 and r['written']==r['warnings']=='0'
            ref[r['task'],r['batch']][r['budget']].extend(float(r[f'rep{i}_s']) for i in (1,2,3))
    raw=read_csv('results/http-phases.csv')
    remaining={(k,a,str(i)):x for k,arms in by_case.items() for a,v in arms.items()
               for i,x in enumerate(v,1)}
    for r in raw:
        k=r['task'],r['batch'],r['mode']
        assert r['series']==('A' if r['engine']=='native' else 'B')
        assert remaining.pop((k,r['engine'],r['rep']))==float(r['http_s'])
    assert not remaining and len(raw)==219
    winners=read_csv('results/selected.csv')
    assert len(winners)==len(by_case)==26
    for r in winners:
        t,b,m=r['task'],r['batch'],r['mode']
        arms=by_case.pop((t,b,m))
        winner=min(('fp4','previous'),key=lambda k:mean(arms[k]))
        assert r['fp4_build']==winner
        baseline=None
        if (t,b) in ref:
            values=min(ref[t,b].values(),key=mean)
            baseline=mean(values)
            assert float(r['vllm_s'])==baseline and int(r['vllm_calls'])==len(values)
        else:
            assert r['vllm_s']=='' and r['vllm_calls']=='0'
        for prefix,arm in [('fp4',winner),('native','native')]:
            x={k.removeprefix(prefix+'_'):v for k,v in r.items() if k.startswith(prefix+'_')}
            if arm not in arms:
                assert arm=='native' and not any(x.values())
                continue
            rows=[z for z in raw if (z['task'],z['batch'],z['mode'],z['engine'])==(t,b,m,arm)]
            assert len(rows)==3
            total=mean(arms[arm])
            server=mean(float(z['server_s']) for z in rows)
            p=mean(float(z['prefill_s']) for z in rows)
            d=0 if r['reply']=='1' else mean(float(z['decode_event_s']) for z in rows)
            assert float(x['http_s'])==total
            assert math.isclose(float(x['handler_other_s']),server-p-d)
            assert math.isclose(float(x['outside_handler_s']),total-server)
            for label,seconds in [('prefill',p),('decode',d),('other',total-p-d)]:
                assert float(x[label+'_s'])==seconds
                assert math.isclose(float(x[label+'_pct']),100*seconds/total)
            if baseline:
                assert float(x['vs_vllm'])==total/baseline
            else:
                assert x['vs_vllm']==''
    assert not by_case
    print('Verified per-case selection, missing references and nested timer arithmetic.')


def restart_files():
    """Exercise launch checks without a GPU, including stale and missing caches."""
    group=run.TASKS['P2']
    name=group['clients'][0][0]
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        cache=root/'tuning with spaces'/name
        record={'tune/file.json':'abcd'}
        for stage in ('tune','vllm'):
            path=root/stage/name
            path.mkdir(parents=True)
            first=stage=='tune'
            meta=dict(server=['vllm','serve','/stock',*group['flags']],settings={},gpu='test',
                      clients=group['clients'],flashinfer_cache=str(cache),before={} if first else record,
                      after=record,start=1 if first else 4,finish=3 if first else 6)
            (path/'launch.json').write_text(json.dumps(meta))
            log=('Saved 92 configs to ' if first else 'Loaded 92 configs from ')+str(cache/'tune/file.json')
            (path/'server.log').write_text(log+(' (92 new, 0 from previous config)' if first else '')+'\n')
        panel.check_restart(root,group)
        for override in ({'before':{}},{'after':{'tune/file.json':'different'}},{'gpu':'changed'},{'start':1}):
            (path/'launch.json').write_text(json.dumps(dict(meta,**override)))
            try:
                panel.check_restart(root,group)
            except ValueError:
                continue
            raise AssertionError(f'Invalid restart accepted for {override}')
        (path/'launch.json').write_text(json.dumps(meta))
        (path/'server.log').write_text('Server started\n')
        try:
            panel.check_restart(root,group)
        except ValueError:
            print('Restart requires matching launch metadata, tuning file and load evidence.')
            return
        raise AssertionError('Missing load record accepted')


def quality():
    books=read_csv('results/quality-books.csv')
    stats=json.loads((ROOT/'results/quality-stats.json').read_text())
    assert stats['model_manifest_sha256'] in (ROOT/'src/fp4/SERVING-SPEC.md').read_text()
    assert len(books)==10 and all(r['windows']=='6' and r['targets']=='6138' for r in books)
    arms={r['model']:r for r in read_csv('results/quality.csv')}
    assert set(arms)=={'BF16','FP8','integer'}
    for arm,r in arms.items():
        loss=mean(float(b[arm]) for b in books)
        assert math.isclose(loss,float(r['nll_nats_per_target']),rel_tol=1e-14)
        assert int(r['complete'])==14027 and int(r['all_questions'])==14042
        assert 0<=int(r['correct_all'])-int(r['correct_complete'])<=15
        assert float(r['kl_nats_per_complete_question'])>=0
    assert float(arms['BF16']['kl_nats_per_complete_question'])==0
    assert float(arms['integer']['kl_nats_per_complete_question']) < float(arms['FP8']['kl_nats_per_complete_question'])
    for arm in ('integer','early_K5V4','early_K6V4'):
        diff=mean(float(r[arm])-float(r['FP8']) for r in books)
        assert diff<stats['loss_upper95_vs_fp8'][arm]
    n=stats['correct_only_fp8']
    m=stats['correct_only_integer']
    assert int(arms['FP8']['correct_complete'])-int(arms['integer']['correct_complete'])==n-m
    p=sum(math.comb(n+m,i) for i in range(m+1))/2**(n+m)
    assert math.isclose(p,stats['mcnemar_one_sided'])
    widths=json.loads((ROOT/'results/key-widths.json').read_text())
    k5,k6=widths['earlier']['early_K5V4'],widths['earlier']['early_K6V4']
    n,m=widths['correct_only_k5'],widths['correct_only_k6']
    assert k5['correct_all']-k6['correct_all']==n-m
    p=min(1,2*sum(math.comb(n+m,i) for i in range(min(n,m)+1))/2**(n+m))
    assert math.isclose(p,widths['mcnemar_two_sided'])
    for bits,x in ((5,k5),(6,k6)):
        assert (x['key_bits'],x['value_bits'])==(bits,4)
        assert (x['complete'],x['all_questions'])==(14027,14042)
        assert 0<=x['correct_all']<=x['all_questions']
        kl=x['kl_nats_per_complete_question']
        diff=kl-float(arms['FP8']['kl_nats_per_complete_question'])
        assert kl>=0 and diff<0 and diff<x['kl_minus_fp8_upper95']
        for bound in (x['kl_minus_fp8_upper95'],stats['loss_upper95_vs_fp8'][f'early_K{bits}V4']):
            assert (bound<=0)==(bits==6)
    print('Recomputed prose means and both paired accuracy tests. KL and bootstrap bounds are archived aggregates.')

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Checks require Python without -O')
    sources()
    data(workloads())
    restart_files()
    cross_device()
    selected_results()
    pilots()
    quality()
