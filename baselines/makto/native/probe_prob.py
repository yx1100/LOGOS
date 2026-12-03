import os
import sys, json, torch, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507')
ds=sys.argv[1]; style=sys.argv[2] if len(sys.argv)>2 else 'prob'
games=BP.load_games(ds)
items=[]
for gi,g in enumerate(games):
    rel=[i for i,e in enumerate(g['events']) if e['release']]
    items.append((gi,rel[-1]))
def messages(g, t):
    m=BP.build_prompt(g,ds,t)
    roles=m['roles']
    quota=', '.join(f'{q} {r}' for r,q in zip(g['quota'],g['role_set']))
    if style=='prob':
        task=(f"For each of the {g['n']} players, estimate the probability of each role: {', '.join(roles)}. "
              f"Output ONLY one JSON object mapping seat numbers 1-{g['n']} to role-probability objects. "
              f"Every seat must have all {len(roles)} roles, values in [0,1], and each seat's values must sum to 1. "
              'Use 2 decimal places. Output a single compact line of JSON with no other text. Example: {"1":{' + ','.join(f'"{r}":{1/len(roles):.2f}' for r in roles) + '},...}')
    else:
        task=(f"Give your single best guess for each of the {g['n']} players. Use role names exactly: {', '.join(roles)}. "
              f"Output exactly {g['n']} lines, one per player, in the form 'Player k: role'.")
    user=m['user'].split('** Belief reconstruction task')[0] + '** Belief reconstruction task\n' + task
    return m['system'], user, m
msgs=[messages(games[gi], t) for gi, t in items]
tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True); tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map='cuda:1',trust_remote_code=True,attn_implementation='sdpa').eval()
texts=[tok.apply_chat_template([{'role':'system','content':s},{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for s,u,_ in msgs]
for b in range(0,len(texts),4):
    enc=tok(texts[b:b+4],return_tensors='pt',padding=True).to(model.device)
    with torch.inference_mode(): out=model.generate(**enc,max_new_tokens=420,do_sample=False,pad_token_id=tok.eos_token_id)
    for k in range(len(enc.input_ids)):
        txt=tok.decode(out[k][enc.input_ids.shape[1]:],skip_special_tokens=True)
        gi=items[b+k][0]; g=games[gi]
        print('=====',ds,'game',gi,'truth',g['roles']); print(txt[:800])
