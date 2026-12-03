import os
import sys, json, re, torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507')
ds=sys.argv[1]
games=BP.load_games(ds)
def messages(g,t):
    m=BP.build_prompt(g,ds,t)
    evil='Morgana or Assassin' if ds=='avalon' else 'Mafia'
    task=(f"Rank ALL {g['n']} players from most to least likely to be on the EVIL team ({evil}). "
          "Use only the public log. Output one line only: a comma-separated list of player numbers in that order, e.g. 3,1,4,...")
    user=m['user'].split('** Belief reconstruction task')[0]+'** Belief reconstruction task\n'+task
    return m['system'],user,m
items=[(gi,[i for i,e in enumerate(g['events']) if e['release']][-1]) for gi,g in enumerate(games)]
tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True); tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map='cuda:1',trust_remote_code=True,attn_implementation='sdpa').eval()
ms=[messages(games[gi],t) for gi,t in items]
texts=[tok.apply_chat_template([{'role':'system','content':s},{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for s,u,_ in ms]
def parse(txt,n):
    # use last line with >=2 numbers if possible
    best=[]
    for line in txt.splitlines():
        nums=[int(x) for x in re.findall(r'\d+',line)]
        seq=[]
        for x in nums:
            if 1<=x<=n and x not in seq: seq.append(x)
        if len(seq)>len(best): best=seq
    return best
rows=[]
for b in range(0,len(texts),4):
    enc=tok(texts[b:b+4],return_tensors='pt',padding=True).to(model.device)
    with torch.inference_mode(): out=model.generate(**enc,max_new_tokens=250,do_sample=False,pad_token_id=tok.eos_token_id)
    for k in range(len(enc.input_ids)):
        txt=tok.decode(out[k][enc.input_ids.shape[1]:],skip_special_tokens=True)
        gi,_=items[b+k]; g=games[gi]; seq=parse(txt,g['n'])
        true={int(s):r for s,r in g['roles'].items()}
        evils=[s for s in range(1,g['n']+1) if true[s] in (('morgana','assassin') if ds=='avalon' else ('mafia',))]
        rank={s:i for i,s in enumerate(seq) if s in range(1,g['n']+1)}
        rows.append({'gi':gi,'seq':seq,'evils':evils,'ranks':[rank.get(s,99) for s in evils],'n':g['n']})
        print('game',gi,'seq',seq,'evils',evils)
def metrics(rows,topk):
    hit=0; tot=0; exact=0; rr=0; cnt=0
    for r in rows:
        pred=set(r['seq'][:topk]); true=set(r['evils'])
        hit+=len(pred&true); tot+=len(true); exact+=int(pred==true)
        for s in true:
            rank=r['ranks'][r['evils'].index(s)]
            rr+=1/(rank+1) if rank<99 else 0; cnt+=1
    return {'top%d_precision'%topk:hit/max(topk*len(rows),1),'top%d_recall'%topk:hit/max(tot,1),'top%d_exact'%topk:exact/len(rows),'mrr':rr/max(cnt,1)}
print(json.dumps({'dataset':ds,'n':len(rows),**metrics(rows, 2 if ds=='avalon' else 2)},indent=1))
print(json.dumps({'dataset':ds,'top1':metrics(rows,1)},indent=1))
