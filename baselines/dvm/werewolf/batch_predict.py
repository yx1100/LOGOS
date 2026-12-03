"""Batched Transformers inference for the Predictor cache.

The shared `baselines/_shared/qwen_openai_server.py` serves one request at a time; this
script loads the same local Qwen3-4B-Instruct-2507 checkpoint and runs length
sorted batches to keep the GPU busy while several users share the server.
Output records are identical to `predict_qwen.py`.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.dvm.werewolf.dvm_common import load_games, parse_predictor_labels, predictor_messages

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', required=True, choices=['dev', 'conf', 'extra'])
    ap.add_argument('--model', default=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=120)
    ap.add_argument('--max-batch-tokens', type=int, default=12000)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--lora', default=None, help='adapter saved by baselines/_shared/pref_train.py')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--log-every', type=int, default=10)
    args = ap.parse_args()

    points = json.load(open(args.points, encoding='utf-8'))
    games = load_games(args.split)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding='utf-8'):
            try:
                r = json.loads(line)
                done.add((int(r['gi']), int(r['cut'])))
            except Exception:
                continue

    jobs, seen = [], set()
    for p in points:
        key = (int(p['gi']), int(p['cut']))
        if key in seen or key in done:
            continue
        seen.add(key)
        jobs.append(key)
    jobs = jobs[args.shard::args.num_shards]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f'{len(done)} cached, {len(jobs)} to run', flush=True)

    print('loading model', flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 device_map='cuda:0', trust_remote_code=True).eval()
    if args.lora:
        from baselines._shared.train_qwen_lora import add_lora
        ck = torch.load(args.lora, map_location='cpu')
        add_lora(model, ck['rank'])
        missing = model.load_state_dict(ck['state'], strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        model.eval()
        print('adapter loaded', args.lora, flush=True)
    print('loaded', flush=True)

    # pre-tokenize prompts and sort by length for efficient padding
    items = []
    for gi, cut in jobs:
        msgs = predictor_messages(games[gi], cut)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors='pt').input_ids[0]
        items.append({'gi': gi, 'cut': cut, 'text': text, 'len': len(ids)})
    items.sort(key=lambda x: x['len'])

    batches, cur = [], []
    for it in items:
        n = len(cur) + 1
        if cur and (n > args.batch_size or max(cur[0]['len'], it['len']) * n > args.max_batch_tokens):
            batches.append(cur)
            cur = []
        cur.append(it)
    if cur:
        batches.append(cur)
    print(f'{len(batches)} batches', flush=True)

    t0 = time.time()
    done_n = 0
    with open(out_path, 'a', encoding='utf-8') as f:
        for bi, batch in enumerate(batches):
            texts = [b['text'] for b in batch]
            enc = tok(texts, return_tensors='pt', padding=True, truncation=False).to(model.device)
            t = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.max_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            gen = out[:, enc['input_ids'].shape[1]:]
            dt = time.time() - t
            decoded = tok.batch_decode(gen, skip_special_tokens=True)
            for b, text in zip(batch, decoded):
                rec = {'gi': b['gi'], 'cut': b['cut'], 'game_id': games[b['gi']]['game_id'],
                       'labels': {str(k): int(v) for k, v in parse_predictor_labels(text).items()},
                       'raw': text, 'elapsed': round(dt / len(batch), 3), 'usage': {}}
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            done_n += len(batch)
            if (bi + 1) % args.log_every == 0 or bi + 1 == len(batches):
                rate = (time.time() - t0) / done_n
                eta = rate * (len(items) - done_n)
                print(f'{done_n}/{len(items)} items  {rate:.2f}s/item  ETA {eta / 60:.0f} min  '
                      f'batch {len(batch)}', flush=True)


if __name__ == '__main__':
    main()
