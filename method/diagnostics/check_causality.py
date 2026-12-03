"""复盘检查：主干是不是因果的。

method/features/extract_features.py 对整局做一次前向，再回头读各个释放点之前的 token 位置。
只有在注意力严格因果时，这些位置才不含未来信息。这一条不成立的话，
到目前为止所有的 AUC 结果都作废，所以单独验一次。

做法：对同一段文本，取前缀前向与整段前向，比较前缀位置上的隐状态。
因果模型两者应当逐位相同（bf16 下留数值容差）。
"""
import json, pathlib, sys
import torch
from transformers import AutoModel, AutoTokenizer

HERE = pathlib.Path(__file__).parents[1]
model_path = sys.argv[1] if len(sys.argv) > 1 else 'Qwen/Qwen3.5-0.8B-Base'

g = json.loads(next(open(HERE.parent / 'data/games.jsonl', encoding='utf-8')))
text = "\n".join(e['text'] for e in g['events'])

tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16,
                                  device_map='cuda', trust_remote_code=True).eval()

ids = tok(text, add_special_tokens=False).input_ids
cut = len(ids) // 3
print(f'{len(ids)} tokens, prefix cut at {cut}')

with torch.inference_mode():
    full = model(torch.tensor([ids], device='cuda'),
                 output_hidden_states=True).hidden_states[-1][0, :cut].float()
    pre = model(torch.tensor([ids[:cut]], device='cuda'),
                output_hidden_states=True).hidden_states[-1][0].float()

diff = (full - pre).abs()
scale = full.abs().mean().item()
print(f'hidden scale {scale:.4f}')
print(f'max abs diff {diff.max().item():.6f}   mean abs diff {diff.mean().item():.6f}')
print(f'relative mean diff {diff.mean().item()/scale:.6f}')
# bf16 前向本身有数值抖动，用相对量判断，不要求逐位相等
print('CAUSAL' if diff.mean().item() / scale < 0.02 else 'NOT CAUSAL — 所有结果作废')
