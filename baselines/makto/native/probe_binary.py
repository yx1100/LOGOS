import os
import sys, json, torch, numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507')
ds=sys.argv[1]; target=sys.argv[2] if len(sys.argv)>2 else 'evil'
games=BP.load_games(ds)
items=[]
for gi,g in enumerate(games):
    t=[i for i,e in enumerate(g['events']) if e['release']][-1]
    for seat in range(1,g['n']+1): items.append((gi,t,seat,g))
def text(g,t,seat):
    m=BP.build_prompt(g,ds,t)
    if target=='evil':
        q='Morgana or the Assassin' if ds=='avalon' else 'a Mafia member'
        task=f"Question: Is Player {seat} on the evil team ({q})? Answer with one word: yes or no."
    else:
        task=f"Question: Is Player {seat} the {target.upper()}? Answer with one word: yes or no."
    user=m['user'].split('** Belief reconstruction task')[0]+'** Belief reconstruction task\n'+task+'\nAnswer:'
    return m['system'],user
tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True); tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map='cuda:1',trust_remote_code=True,attn_implementation='sdpa').eval()
ids={'yes':[tok.encode(w,add_special_tokens=False)[0] for w in ['yes','Yes',' yes',' Yes',' YES','YES']],'no':[tok.encode(w,add_special_tokens=False)[0] for w in ['no','No',' no',' No',' NO','NO']]}
print('ids',ids)
texts=[]
for gi,t,seat,g in items:
    s,u=text(g,t,seat)
    chat=tok.apply_chat_template([{'role':'system','content':s},{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    texts.append(chat+' ')
probs=[]
for b in range(0,len(texts),4):
    enc=tok(texts[b:b+4],return_tensors='pt',padding=True,truncation=True,max_length=6144).to(model.device)
    with torch.inference_mode(): logits=model(**enc,logits_to_keep=1).logits[:,-1,:]
    lp=torch.log_softmax(logits.float(),-1)
    for j in range(len(enc.input_ids)):
        pyes=float(torch.exp(torch.logsumexp(lp[j,ids['yes']],0))); pno=float(torch.exp(torch.logsumexp(lp[j,ids['no']],0))); pyes=pyes/max(pyes+pno,1e-9)
        probs.append(pyes)
# group
from collections import defaultdict
bygame=defaultdict(list)
for (gi,t,seat,g),p in zip(items,probs): bygame[gi].append((seat,p))
top_hit=exact=0; tot=0; mrr=0
for gi,g in enumerate(games):
    arr=sorted(bygame[gi], key=lambda x:-x[1]); seq=[s for s,p in arr]
    true={int(s):r for s,r in g['roles'].items()}
    evils=[s for s in range(1,g['n']+1) if true[s] in (('morgana','assassin') if ds=='avalon' else ('mafia',))]
    k=2 if ds=='avalon' else len(evils)
    pred=set(seq[:k]); te=set(evils)
    top_hit+=len(pred&te); tot+=len(te); exact+=int(pred==te)
    rank={s:i for i,s in enumerate(seq)}
    mrr+=np.mean([1/(rank[s]+1) for s in evils])
print(json.dumps({'dataset':ds,'target':target,'n':len(games),'topk_precision':top_hit/max((2 if ds=='avalon' else sum(len([s for s in range(1,g['n']+1) if g['roles'][str(s)]=='mafia']) for g in games)),1),'recall':top_hit/max(tot,1),'exact':exact/len(games),'mrr':float(mrr/len(games))},indent=1))
# print per game first 5
for gi in range(min(5,len(games))):
    g=games[gi]; arr=sorted(bygame[gi],key=lambda x:-x[1]); print('game',gi,'rank',[s for s,p in arr],'p',[round(p,2) for s,p in arr],'true',g['roles'])
