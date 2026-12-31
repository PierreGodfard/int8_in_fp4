"""Render the independent set exactly once with the pinned tokenizer and fixed template date."""
import json
from pathlib import Path
from transformers import AutoTokenizer
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import check_file, PINS

if len(sys.argv)!=3:
    raise SystemExit("usage: render.py TOKENIZER WORK_DIR")
tokenizer=Path(sys.argv[1])
folder=Path(sys.argv[2])
check_file(tokenizer/'tokenizer.json',PINS['tokenizer_sha256'])
check_file(folder/'calibration_v1.jsonl',PINS['text'])
folder.mkdir(exist_ok=True)
tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True)
rows=[json.loads(s) for s in (folder/'calibration_v1.jsonl').read_text().splitlines()]
def encode(r):
    if r['chat']:
        text=tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=False,date_string='26 Jul 2024')
        ids=tok(text,add_special_tokens=False).input_ids
    else:
        ids=[tok.bos_token_id]+tok(r['text'],add_special_tokens=False).input_ids
    assert ids[0]==tok.bos_token_id and ids[1]!=tok.bos_token_id
    return np.array(ids[:r['max_tokens']],dtype=np.int32)
pairs=[(r,encode(r)) for r in rows]
initial=sum(len(a) for _,a in pairs); trims=[]
if initial>200000:
    for name,drop in [('wc_long rank >= 3',lambda r:r['bucket'].startswith('wc_long_') and r['rank']>=3),
                      ('edu_long rank >= 4',lambda r:r['bucket']=='edu_long' and r['rank']>=4)]:
        pairs=[(r,a) for r,a in pairs if not drop(r)];trims.append(name)
        if sum(len(a) for _,a in pairs)<=200000:break
if sum(len(a) for _,a in pairs)>200000:
    pairs=[(r,a[:3072] if r['max_tokens']==4096 else a) for r,a in pairs];trims.append('4096 to 3072')
assert sum(len(a) for _,a in pairs)<=200000
np.savez_compressed(folder/'tokens.npz',**{f'r{i}':a for i,(_,a) in enumerate(pairs)})
r=dict(initial_tokens=initial,fitted_tokens=sum(len(a) for _,a in pairs),trims=trims,sequences=len(pairs),
       date_string='26 Jul 2024',lengths=[(r['id'],len(a)) for r,a in pairs])
(folder/'tokens.json').write_text(json.dumps(r,indent=2)+'\n')
print({k:v for k,v in r.items() if k!='lengths'})

check_file(folder/'tokens.npz',PINS['tokens'])
