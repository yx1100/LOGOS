import os
import sys, json, re, torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507')
ds=sys.argv[1]; style=sys.argv[2] if len(sys.argv)>2 else 'top1'
games=BP.load_games(ds)
def messages(g,t):
    m=BP.build_prompt(g,ds,t); roles=m['roles']
    if style=='prob':
        task=(f"For each of the {g['n']} players, estimate the probability of each role: {', '.join(roles)}. "
              f"Output ONLY one JSON object mapping seat numbers 1-{g['n']} to role-probability objects. "
              f"Every seat must have all {len(roles)} roles, values in [0,1], and each seat's values must sum to 1. "
              'Use 2 decimal places. Output a single compact line of JSON with no other text.')
    else:
        task=(f"Give your single best guess for each of the {g['n']} players. Use role names exactly: {', '.join(roles)}. "
              f"Output exactly {g['n']} lines, one per player, in the form 'Player k: role', and nothing else.")
    user=m['user'].split('** Belief reconstruction task')[0]+'** Belief reconstruction task\n'+task
    return m['system'],user,m
items=[(gi,[i for i,e in enumerate(g['events']) if e['release']][-1]) for gi,g in enumerate(games)]
tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True); tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map='cuda:1',trust_remote_code=True,attn_implementation='sdpa').eval()
ms=[messages(games[gi],t) for gi,t in items]
texts=[tok.apply_chat_template([{'role':'system','content':s},{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for s,u,_ in ms]
def parse_hard(txt,n,roles):
    out={}
    for line in txt.splitlines():
        mm=re.match(r'\s*(?:Player\s*)?P?(\d+)\s*[:：]\s*([a-zA-Z ]+)',line)
        if mm and 1<=int(mm.group(1))<=n:
            w=mm.group(2).strip().lower()
            w=w.replace('loyal ','')
            if w in roles: out[int(mm.group(1))]=w
    return out
def parse_prob(txt,n,roles):
    mm=re.search(r'\{.*\}',txt,re.S)
    if not mm: return {}
    try: d=json.loads(mm.group(0))
    except Exception: return {}
    out={}
    for k,v in d.items():
        try: s=int(k)
        except: continue
        if isinstance(v,dict):
            q={r:float(v.get(r,0)) for r in roles}; z=sum(q.values())
            if z>0: q={r:x/z for r,x in q.items()}
            out[s]=max(q,key=q.get)
    return out
correct=nseat=exact=0; evil_exact=0; evil_hit=evil_n=0; parsed_n=0
for b in range(0,len(texts),4):
    enc=tok(texts[b:b+4],return_tensors='pt',padding=True).to(model.device)
    with torch.inference_mode(): out=model.generate(**enc,max_new_tokens=420,do_sample=False,pad_token_id=tok.eos_token_id)
    for k in range(len(enc.input_ids)):
        txt=tok.decode(out[k][enc.input_ids.shape[1]:],skip_special_tokens=True)
        gi,_=items[b+k]; g=games[gi]; n=g['n']; roles=BP.roles_avalon() if ds=='avalon' else BP.roles_mafia()
        pred=parse_prob(txt,n,roles) if style=='prob' else parse_hard(txt,n,roles)
        if pred: parsed_n+=1
        true={int(s):r for s,r in g['roles'].items()}
        ok=[pred.get(s)==true[s] for s in range(1,n+1)]
        correct+=sum(ok); nseat+=n; exact+=int(sum(ok)==n)
        if ds=='avalon':
            pe={s for s in range(1,n+1) if pred.get(s) in ('morgana','assassin')}
            te={s for s in range(1,n+1) if true[s] in ('morgana','assassin')}
            evil_exact+=int(pe==te)
        else:
            pe={s for s in range(1,n+1) if pred.get(s)=='mafia'}
            te={s for s in range(1,n+1) if true[s]=='mafia'}
            evil_hit+=len(pe&te); evil_n+=len(te); evil_exact+=int(pe==te)
print(json.dumps({'dataset':ds,'style':style,'parsed':parsed_n,'n':len(games),'seat_acc':correct/nseat,'exact_game':exact/len(games),'evil_exact':evil_exact/len(games),'evil_recall':evil_hit/max(evil_n,1)},indent=1))
