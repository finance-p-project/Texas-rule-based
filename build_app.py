"""Embed completed policies and clearly labelled trial policy in one offline HTML."""
import json
from pathlib import Path
BASE=Path(__file__).resolve().parent

def build():
    data={}
    for folder in ('demo','reinforce_results'):
        for p in sorted((BASE/folder).glob('policy_*.json')):
            d=json.loads(p.read_text(encoding='utf8'))
            data[f"{folder}_{d['seed']}"]=d
    s=(BASE/'app_template.html').read_text(encoding='utf8').replace('<script>/* data */</script>','<script>window.V2_POLICIES='+json.dumps(data,separators=(',',':'),allow_nan=False)+';</script>',1)
    target=BASE/'holdem_ai_arena_v3.html';temp=target.with_suffix('.tmp');temp.write_text(s,encoding='utf8');temp.replace(target)
    print('Updated:',target,flush=True)
if __name__=='__main__':build()
