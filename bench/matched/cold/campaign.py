"""C16384 on one isolated, already provisioned B300. Deadline is absolute UTC epoch."""
import sys,time,os,signal,subprocess,json,hashlib,shlex,re
from pathlib import Path
from argparse import ArgumentParser
sys.path.insert(0,str(Path(__file__).resolve().parent))
from check import (digest,emit,check,read,Audit,screen,confirmation,choose,verify,
                   STOCK,PARAMETERS,STREAM,BATCHES,p2_source,guard_for,cache_state,HTTP_HASHES,DRIVER_HASH)

def run_command(cmd):
    return subprocess.check_output(cmd,text=True,timeout=10).strip()

def gpu():
    ids=run_command(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader']).splitlines()
    check(len(ids)==1 and re.fullmatch('GPU-[0-9a-fA-F-]+',ids[0]),'single GPU expected')
    return ids[0]

def seed_file(out,arm,source):
    e=source['fingerprint']
    src=out.parent/'http'/'P2'/'cache'/arm/e['file']
    cache=out/'cache'/arm
    target=cache/e['file']
    check(src.resolve()!=target.resolve() and not target.is_symlink() and
          not target.parent.is_symlink() and not cache.is_symlink(),'cache must be private')
    if not target.exists():
        check(not cache_state(cache),(cache,'untrusted initial cache'))
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix('.pending')
        tmp.write_bytes(src.read_bytes())
        check(digest(tmp)==e['hash'],(arm,'source changed while copying'))
        tmp.replace(target)
    check(digest(target)==e['hash'] and not target.samefile(src),(arm,'unsafe or changed seed'))

def stop(proc):
    if proc.poll() is not None:return
    for code in (signal.SIGTERM,signal.SIGKILL):
        try:os.killpg(proc.pid,code)
        except ProcessLookupError:pass
        try:
            proc.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:pass

def note(*xs):
    print('cold',int(time.time()),*xs,flush=True)

def run(args):
    out=args.output
    release=args.release
    driver=release/'bench'/'prefill.py'
    audit=Audit()
    if not args.dry_run:
        check(time.time()<args.deadline,'cold deadline has expired')
        out.mkdir(parents=True,exist_ok=True)
        check(DRIVER_HASH==digest(driver)==digest(Path(__file__).resolve().with_name('prefill.py')),'cold driver differs from validated copy')
        check(read(args.stream.with_suffix('.json'))['sha256']==STREAM,'wrong stream')
        initial=gpu()
        for k in ['ST_MODEL_DIR','PLANS517']:
            check(os.getenv(k) and Path(os.environ[k]).exists(),k+' not set')
        note('start',out,'available_s',round(args.deadline-time.time()))

    def visit(tag,arm,levels):
        name=tag+'-'+arm
        d=out/name
        setting=arm if arm in STOCK else None
        if tag=='tune':
            if args.dry_run:
                print('seed',arm,'from',out.parent/'http'/'P2'/'cache'/arm)
                return
            source=p2_source(out.parent/'http',arm)
            check(source['gpu']==initial and source['model']==str(args.model)
                  and source['stream']==str(args.stream) and source['release']==str(release),
                  (arm,'different P2 assets or device'))
            for k in ('run.py','client.py','groups.json','stock_files.json','check_controls.py'):
                check(digest(release/'bench'/k)==HTTP_HASHES[k],(k,'P2 code drift'))
            record=out/('source-'+arm+'.json')
            if record.exists():check(read(record)==source,'changed P2 cache source')
            else:emit(record,source)
            seed_file(out,arm,source)
            audit.attach(out,arm)
            note('seed',arm,'origin','worker' if arm in audit.fallback else 'P2',audit.configs[arm][0])
            return
        stage='confirm' if tag.startswith('confirm') else tag
        cmd=[sys.executable,'-IBu',str(driver),'--arm','vllm' if setting else arm,
             '--stream',str(args.stream),'--stage',stage,'--output',str(d/'measure.jsonl'),
             '--batches',','.join(map(str,levels))]
        if setting:cmd+=['--setting',arm,'--model',str(args.model)]
        else:cmd+=['--tree',str(args.trees/arm)]
        if tag=='confirm2':cmd+=['--reverse']
        if args.dry_run:
            print(shlex.join(cmd))
            return
        cache=out/'cache'/arm
        def restart_if_miss():
            if not setting or stage!='screen' or (d/'measure.jsonl').stat().st_size:return False
            archived=out/('tune-'+arm)
            check(arm not in audit.fallback and not archived.exists(),(arm,'repeated key miss'))
            d.rename(archived)
            audit.observe(archived,'tune',arm,levels)
            note('validated new natural key, restarting before any measurements',arm,audit.configs[arm][0])
            visit(tag,arm,levels)
            return True
        if (d/'launch.json').exists() and read(d/'launch.json').get('returncode')==0:
            # The resume path validates the full earlier record and never re-times completed visits.
            check(read(d/'launch.json')['gpu']==initial,'cannot resume on another GPU')
            if restart_if_miss():return
            audit.observe(d,tag,arm,levels)
            note('resumed',name)
            return
        if d.exists():
            check(not (d/'measure.jsonl').exists() or not (d/'measure.jsonl').stat().st_size,
                  'partial timings retained, resolve before retry')
            failed=out/('failed-'+name+'-'+str(time.time_ns()))
            d.rename(failed)
            if setting and stage=='screen' and arm not in audit.fallback and cache_state(cache)!=audit.configs[arm][2]:
                cache.rename(failed/'failed-cache')
                seed_file(out,arm,audit.sources[arm])
        check(time.time()<args.deadline-20,'insufficient remaining time')
        env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TRANSFORMERS_OFFLINE='1',
                 HF_HUB_OFFLINE='1',VLLM_USE_V2_MODEL_RUNNER='0',VLLM_ENABLE_V1_MULTIPROCESSING='0',
                 VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',PREFILL501='bounded',
                 PYTHONUNBUFFERED='1',NO_COLOR='1')
        meta=dict(name=name,cmd=cmd,gpu=initial,stream=STREAM,driver=digest(driver))
        if setting:
            cache.mkdir(parents=True,exist_ok=True)
            env['VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR']=str(cache)
            before=cache_state(cache)
            check(before==audit.configs[arm][2],(name,'tactics changed'))
            guard=guard_for(cache,d/'log.txt',audit.configs[arm],stage=='screen' and arm not in audit.fallback)
            env['PREFILL541_GUARD']=json.dumps(guard)
            meta.update(cache=str(cache),before=before,parameters=PARAMETERS[arm],guard=guard,
                        source_campaign_sha=audit.sources[arm]['proof']['campaign.json'])
        else:meta['variant']=digest(release/'src'/arm/'variant517.json')
        d.mkdir()
        meta['start']=time.time()
        emit(d/'start.json',meta)
        note('launch',name,levels,'available_s',int(args.deadline-time.time()))
        with (d/'log.txt').open('xb') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                timeout=min(args.deadline-time.time()-10,700 if setting and stage=='screen' else 420)
                proc.wait(max(1,timeout))
            finally:
                stop(proc)
                meta.update(end=time.time(),returncode=proc.returncode,log_sha=digest(d/'log.txt'))
                if (d/'measure.jsonl').exists():meta['measure_sha']=digest(d/'measure.jsonl')
                if setting:meta['after']=cache_state(cache)
                emit(d/'launch.json',meta)
        if proc.returncode:
            note('FAILED',name,'see',d/'log.txt')
            raise RuntimeError((name,proc.returncode))
        if restart_if_miss():return
        audit.observe(d,tag,arm,levels)
        means=[(b,round(sum(xs)/len(xs),6)) for b in levels if (xs:=audit.values.get((tag,arm,b)))]
        note('pass',name,means,'elapsed',round(meta['end']-meta['start'],2))
    for step in screen():visit(*step)
    if args.dry_run:
        selected={str(b):dict(fp4='pilot-537',vllm=['standard','compact']) for b in BATCHES}
    else:
        selected=choose(audit.values)
        selection=out/'selection.json'
        if selection.exists():check(read(selection)==selected,'prior selection mismatch')
        else:emit(selection,selected)
        note('selected',selected)
    for step in confirmation(selected):visit(*step)
    if not args.dry_run:
        report=verify(out)
        emit(out/'report.json',report)
        note('complete',report)

def main():
    p=ArgumentParser()
    for k in ('release','trees','model','stream','output'):
        p.add_argument('--'+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    def done(_,__):raise SystemExit(143)
    signal.signal(signal.SIGTERM,done)
    run(args)
if __name__=='__main__':main()
