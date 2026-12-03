import os
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines.makto.native.belief_prompts as BP
from transformers import AutoModelForCausalLM, AutoTokenizer
g=BP.load_games('avalon')[0]
m=BP.build_prompt(g,'avalon',334)
tok=AutoTokenizer.from_pretrained(os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'),trust_remote_code=True)
model=AutoModelForCausalLM.from_pretrained(os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'),dtype=torch.bfloat16,device_map='cuda:0',trust_remote_code=True,attn_implementation='sdpa').eval()
msgs=[{'role':'system','content':m['system']},{'role':'user','content':m['user']+'\n\nFirst reason briefly about each player, then finish with the answer lines.'}]
text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
enc=tok(text,return_tensors='pt',add_special_tokens=False).to(model.device)
with torch.inference_mode():
    out=model.generate(**enc,max_new_tokens=700,do_sample=False)
print(tok.decode(out[0][enc.input_ids.shape[1]:],skip_special_tokens=True))
