"""Token-probability readout of the Predictor.

The Predictor's text answer is a hard label per seat. This script teacher-forces the model's own greedy
answer (already cached by batch_predict.py) and reads, at each seat, the next-token distribution
restricted to the first tokens of the five role words (狼 / 预言 / 女 / 猎 / 平民). The result is a
(9, 5) role distribution per checkpoint that keeps the model's uncertainty, which the hard-label
readout throws away. Output npz: keys (n, 2) = (gi, cut), probs (n, 9, 5).

    python -m baselines.dvm.werewolf.soft_readout --split dev --raw <jsonl,...> [--lora adapter.pt] --out x.npz
"""
import argparse, glob, json, re, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.dvm.werewolf.dvm_common import load_games, predictor_messages, ROLE_CN

SEAT_RE = re.compile(r'([1-9])\s*号?\s*[:：]\s*')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['dev', 'conf', 'extra'])
    ap.add_argument('--raw', required=True, help='comma separated globs of batch_predict jsonl files')
    ap.add_argument('--out', required=True); ap.add_argument('--lora', default=None)
    ap.add_argument('--model', default=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))
    ap.add_argument('--max-batch-tokens', type=int, default=30000); ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    raws = {}
    for pat in a.raw.split(','):
        for f in sorted(glob.glob(pat)):
            for line in open(f, encoding='utf-8'):
                r = json.loads(line); raws[(int(r['gi']), int(r['cut']))] = r['raw']
    keys = sorted(raws)[a.shard::a.num_shards]
    if a.limit: keys = keys[:a.limit]
    games = load_games(a.split)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda:0', trust_remote_code=True).eval()
    if a.lora:
        from baselines._shared.train_qwen_lora import add_lora
        ck = torch.load(a.lora, map_location='cpu'); add_lora(model, ck['rank'])
        miss = model.load_state_dict(ck['state'], strict=False); assert not miss.unexpected_keys
        model.eval()
    role_tok = [tok(r, add_special_tokens=False).input_ids[0] for r in ROLE_CN]
    assert len(set(role_tok)) == 5, role_tok
    head = model.lm_head.weight[role_tok].float()           # (5, d)
    items = []
    for gi, cut in keys:
        text = tok.apply_chat_template(predictor_messages(games[gi], cut), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(text, add_special_tokens=False).input_ids
        raw = re.sub(r'([:：])[ \t]+', r'\1', raws[(gi, cut)])   # some adapters write '1号: 狼人'; the space splits the first role token into bytes, so teacher-force the unspaced form
        enc = tok(raw, add_special_tokens=False, return_offsets_mapping=True)
        pos = {}
        for m in SEAT_RE.finditer(raw):
            s = int(m.group(1))
            for ti, (st, en) in enumerate(enc['offset_mapping']):
                if st >= m.end() and s not in pos:
                    pos[s] = ti; break
        items.append({'key': (gi, cut), 'ids': p_ids + enc['input_ids'], 'P': len(p_ids), 'pos': pos})
    items.sort(key=lambda x: len(x['ids']))
    batches, cur = [], []
    for it in items:
        if cur and len(it['ids']) * (len(cur) + 1) > a.max_batch_tokens:
            batches.append(cur); cur = []
        cur.append(it)
    if cur: batches.append(cur)
    out_keys, out_p = [], []
    t0 = time.time()
    for bi, batch in enumerate(batches):
        L = max(len(x['ids']) for x in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id, device='cuda:0'); att = torch.zeros_like(ids)
        for j, x in enumerate(batch):
            ids[j, :len(x['ids'])] = torch.tensor(x['ids'], device='cuda:0'); att[j, :len(x['ids'])] = 1
        with torch.no_grad():
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
            for j, x in enumerate(batch):
                pr = np.full((9, 5), 0.2, np.float32)
                for s, ti in x['pos'].items():
                    q = h[j, x['P'] + ti - 1].float() @ head.T
                    pr[s - 1] = torch.softmax(q, -1).cpu().numpy()
                out_keys.append(x['key']); out_p.append(pr)
        if (bi + 1) % 20 == 0 or bi + 1 == len(batches):
            print(f'{len(out_keys)}/{len(items)}  {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(a.out, keys=np.array(out_keys), probs=np.stack(out_p))
    print('saved', a.out, len(out_keys))


if __name__ == '__main__':
    main()
