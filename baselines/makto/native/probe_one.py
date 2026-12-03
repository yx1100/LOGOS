import os
import sys, torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
from transformers import AutoModelForCausalLM, AutoTokenizer
ds=sys.argv[1]; gi=int(sys.argv[2]); style=sys.argv[3]
g=BP.load_games(ds)[gi]; t=[i for i,e in enumerate(g['events']) if e['release']][-1]
m=BP.build_prompt(g,ds,t); roles=m['roles']
task=(f"Give your single best guess for each of the {g['n']} players. Use role names exactly: {', '.join(roles)}. Output exactly {g['n']} lines, one per player, in the form 'Player k: role', and nothing else.")
user=m['user'].split('** Belief reconstruction task')[0]+'** Belief reconstruction task\n'+task
tok=AutoTokenizer.from_pretrained(os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'),trust_remote_code=True)
model=AutoModelForCausalLM.from_pretrained(os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'),dtype=torch.bfloat16,device_map='cuda:1',trust_remote_code=True,attn_implementation='sdpa').eval()
text=tok.apply_chat_template([{'role':'system','content':m['system']},{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
enc=tok(text,return_tensors='pt',add_special_tokens=False).to(model.device)
with torch.inference_mode(): out=model.generate(**enc,max_new_tokens=800,do_sample=False,pad_token_id=tok.eos_token_id)
print(tok.decode(out[0][enc.input_ids.shape[1]:],skip_special_tokens=True))
