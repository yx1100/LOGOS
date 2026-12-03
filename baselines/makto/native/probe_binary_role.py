import os
import sys, json, torch, numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507')
ds='avalon'; targets=['merlin','percival','servant']
games=BP.load_games(ds)
items=[]
for gi,g in enumerate(games):
    t=[i for i,e in enumerate(g['events']) if e['release']][-1]
    for target in targets:
        for seat in range(1,g['n']+1): items.append((gi,t,target,seat,g))
def text(g,t,target,seat):
    m=BP.build_prompt(g,ds,t)
    task=f"Question: Is Player {seat} the {target.upper()}? Answer with one word: yes or no."
    user=m['user'].split('** Belief reconstruction task')[0]+'** Belief reconstruction task\n'+task+'\nAnswer:'
    return m['system'],user
tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True); tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map='cuda:1',trust_remote_code=True,attn_implementation='sdpa').eval()
yes=[tok.encode(w,add_special_tokens=False)[0] for w in ['yes','Yes',' yes',' Yes',' YES','YES']]
no=[tok.encode(w,add_special_tokens=False)[0] for w in ['no','No',' no',' No',' NO','NO']]
texts=[]
for gi,t,target,seat,g in items:
    s,u=text(g,t,target,seat); chat=tok.apply_chat_template([{'role':'system','content':s},{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False); texts.append(chat+' ')
probs=[]
for b in range(0,len(texts),6):
    enc=tok(texts[b:b+6],return_tensors='pt',padding=True,truncation=True,max_length=6144).to(model.device)
    with torch.inference_mode(): lp=torch.log_softmax(model(**enc,logits_to_keep=1).logits[:,-1,:].float(),-1)
    py=torch.exp(torch.logsumexp(lp[:,yes],-1)); pn=torch.exp(torch.logsumexp(lp[:,no],-1))
    probs+= (py/(py+pn).clamp_min(1e-9)).cpu().tolist()
from collections import defaultdict
res=defaultdict(list)
for (gi,t,target,seat,g),p in zip(items,probs): res[(target,gi)].append((seat,p))
for target in targets:
    top1=0; mrr=0; n=0; exact=0
    for gi,g in enumerate(games):
        arr=sorted(res[(target,gi)],key=lambda x:-x[1]); seq=[s for s,p in arr]
        true=[s for s in range(1,g['n']+1) if g['roles'][str(s)]==target]
        top1+=int(seq[0] in true); rank={s:i for i,s in enumerate(seq)}; mrr+=np.mean([1/(rank[s]+1) for s in true]); n+=1
        exact+=int(seq[0] in true)
    print(target,'top1',top1/n,'mrr',mrr/n,'exact',exact/n)
    for gi in range(3):
        arr=sorted(res[(target,gi)],key=lambda x:-x[1]); g=games[gi]
        print(' ',gi,'rank',[s for s,p in arr],'p',[round(p,2) for s,p in arr],'truth',g['roles'])
