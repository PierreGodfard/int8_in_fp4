"""Check B200 input matching, selection, tuning and Appendix L."""
from pathlib import Path
import sys, re
from statistics import mean
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'paper'))
import b200 as b

def run():
    calls=b.read('b200-observations')
    original=b.read('observations')
    results=b.summarize(calls,original)
    assert b.read('b200-matched')==[{k:str(v) for k,v in r.items()} for r in results]
    assert b.table(results,b.read('matched'))==(root/'paper/generated/b200-matched.tex').read_text().splitlines()
    assert b.overview(results,b.read('matched'))==(root/'paper/generated/b200-overview.tex').read_text().splitlines()
    for x in results:
        t=x['task']
        def avg(arm,stage):
            vals=[float(row['elapsed_s']) for row in calls if row['task']==t and row['configuration']==arm
                  and row['stage']==stage and int(row['draw'])>0]
            assert len(vals)==(3 if stage=='screen' or arm=='native' else 6)
            return mean(vals)
        finalists=sorted(b.STOCK,key=lambda a:avg(a,'screen'))[:2]
        v=min(avg(a,'confirm') for a in finalists)
        assert x['native_x']==avg('native','confirm')/v and x['vllm_s']==v
    evidence=b.read('b200-tuning')
    assert [row['configuration'] for row in evidence]==list(b.STOCK)
    for row in evidence:
        assert int(row['saved'])>0 and re.fullmatch('[0-9a-f]{64}',row['sha256'])
        assert int(row['verified_restarts'])*4==sum(x['configuration']==row['configuration'] for x in calls)
    for corrupted in [calls[:-1],calls+calls[:1],*[ [dict(calls[0],**change),*calls[1:]] for change in
                  [dict(elapsed_s='nan'),dict(input_sha256='0'*64),dict(draw=1),dict(launch=2)]]]:
        try:b.summarize(corrupted,original)
        except ValueError:continue
        raise AssertionError('Changed observation accepted')
    print('Validated B200 prompt pairing, finalist selection, both launch orders, tuning evidence and Appendix L.')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Checks require Python without -O')
    run()
