import os
import sys, json, re, torch, numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507')
ds=sys.argv[1]
games=BP.load_games(ds); targets=sys.argv[2].split(',') if len(sys.argv)>2 else ['merlin','percival']
def messages(g,t,target):
    m=BP.build_prompt(g,ds,t)
    task=(f"Rank ALL {g['n']} players from most to least likely to be the {target.upper()} role in this game. "
          "Use only the public log. Output one line only: a comma-separated list of player numbers in that order.")
    user=m['user'].split('** Belief reconstruction task')[0]+'** Belief reconstruction task\n'+task
    return m['system'],user
items=[(gi,[i for i,e in enumerate(g['events']) if e['release']][-1],target) for gi,g in enumerate(games) for target in targets]
tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True); tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map='cuda:1',trust_remote_code=True,attn_implementation='sdpa').eval()
ms=[messages(games[gi],t,target) for gi,t,target in items]
texts=[tok.apply_chat_template([{'role':'system','content':s},{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for s,u in ms]
def parse(txt,n):
    best=[]
    for line in txt.splitlines():
        nums=[int(x) for x in re.findall(r'\d+',line)]; seq=[]
        for x in nums:
            if 1<=x<=n and x not in seq: seq.append(x)
        if len(seq)>len(best): best=seq
    return best
res={t:[] for t in targets}
for b in range(0,len(texts),4):
    enc=tok(texts[b:b+4],return_tensors='pt',padding=True).to(model.device)
    with torch.inference_mode(): out=model.generate(**enc,max_new_tokens=200,do_sample=False,pad_token_id=tok.eos_token_id)
    for k in range(len(enc.input_ids)):
        txt=tok.decode(out[k][enc.input_ids.shape[1]:],skip_special_tokens=True)
        gi,_,target=items[b+k]; g=games[gi]; seq=parse(txt,g['n'])
        true={int(s):r for s,r in g['roles'].items()}
        tgt=[s for s in range(1,g['n']+1) if true[s]==target]
        rank={s:i for i,s in enumerate(seq)}
        res[target].append({'gi':gi,'seq':seq,'tgt':tgt,'rank':[rank.get(s,99) for s in tgt]})
for t in targets:
    rows=res[t]; mrr=np.mean([1/(r+1) if r<99 else 0 for row in rows for r in row['rank']])
    top1=np.mean([row['seq'][0] in row['tgt'] if row['seq'] else 0 for row in rows])
    print(t,'n',len(rows),'mrr',round(float(mrr),3),'top1',round(float(top1),3))
    for row in rows[:5]: print(' ',row)
