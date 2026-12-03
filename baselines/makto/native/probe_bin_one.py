import os
import sys, torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
from transformers import AutoModelForCausalLM, AutoTokenizer
ds='avalon'; gi=0; seat=1
g=BP.load_games(ds)[gi]; t=[i for i,e in enumerate(g['events']) if e['release']][-1]
m=BP.build_prompt(g,ds,t)
task=f"Question: Is Player {seat} on the evil team (Morgana or the Assassin)? Answer with one word: yes or no."
user=m['user'].split('** Belief reconstruction task')[0]+'** Belief reconstruction task\n'+task+'\nAnswer:'
tok=AutoTokenizer.from_pretrained(os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'),trust_remote_code=True)
model=AutoModelForCausalLM.from_pretrained(os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'),dtype=torch.bfloat16,device_map='cuda:1',trust_remote_code=True,attn_implementation='sdpa').eval()
chat=tok.apply_chat_template([{'role':'system','content':m['system']},{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
text=chat+' '
enc=tok(text,return_tensors='pt',add_special_tokens=False).to(model.device)
with torch.inference_mode(): lg=model(**enc,logits_to_keep=1).logits[:,-1,:].float()
lp=torch.log_softmax(lg,-1)
top=torch.topk(lp[0],20)
print('last chars',repr(text[-40:]))
for i,(v,idx) in enumerate(zip(top.values.tolist(),top.indices.tolist())):
    print(i, repr(tok.decode([idx])), round(float(v),3))
for s in ['Yes','No','yes','no',' Yes',' No',' true',' false','True','False']:
    ids=tok.encode(s,add_special_tokens=False); print(repr(s),ids,[round(float(lp[0,i]),3) for i in ids])
