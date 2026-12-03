"""Run the DVM-style structural Predictor with local Qwen3-4B on AvalonLogs.

AvalonLogs has no speech; the prompt contains only proposals / party votes /
quest outcomes.  The model outputs a per-seat 5-role distribution at every
round-end checkpoint.  No paid API is used.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baselines._shared.avalogs_native.qwen_common as QC

MODEL = os.environ.get('QWEN_PATH', os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))


def select_game_indices(games, splits):
    """Reproduce xgame.logs_main and the dev subset used by common.py."""
    perm = np.random.default_rng(0).permutation(len(games))
    k = len(games) // 5
    test = set(int(x) for x in perm[:k])
    pool = [int(x) for x in perm[k:]]
    dev_rng = np.random.default_rng(12345)
    dev = set(int(pool[i]) for i in dev_rng.permutation(len(pool))[:300])
    out = set()
    for s in splits.split(','):
        if s == 'test':
            out |= test
        elif s == 'dev':
            out |= dev
        elif s == 'train':
            out |= set(pool) - dev
        elif s == 'all':
            out |= set(range(len(games)))
        else:
            raise ValueError(s)
    return sorted(out)


def parse_dist(text, n):
    out = {}
    if not text:
        return out
    m = re.search(r'\{.*\}', text, re.S)
    raw = m.group(0) if m else text
    try:
        obj = json.loads(raw)
    except Exception:
        obj = None
    if isinstance(obj, dict):
        for s, d in obj.items():
            try:
                seat = int(s)
            except Exception:
                continue
            if not (1 <= seat <= n) or not isinstance(d, dict):
                continue
            p = np.array([float(d.get(r, 0.0)) for r in QC.ROLES], dtype=np.float32)
            p = np.clip(p, 0, None)
            if p.sum() > 0:
                out[seat] = (p / p.sum()).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--mode', default='round_end', choices=['round_end', 'phase'])
    ap.add_argument('--splits', default='test,dev')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max-new', type=int, default=220)
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    games = QC.load_games(args.root)
    idx = select_game_indices(games, args.splits)
    items = []
    for gi in idx:
        g = games[gi]
        for t in QC.checkpoint_rel_indices(g, args.mode):
            items.append((gi, g['game_id'], t, QC.rel_indices(g)[t]))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding='utf-8'):
            try:
                r = json.loads(line)
                done.add((r['game_id'], r['rel']))
            except Exception:
                pass
    todo = [x for x in items if (x[1], x[2]) not in done]
    print(f'{args.mode} {args.splits}: {len(items)} checkpoints, {len(done)} cached, {len(todo)} to run', flush=True)
    if args.limit:
        todo = todo[:args.limit]
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=args.device,
                                                 trust_remote_code=True, attn_implementation='sdpa').eval()
    built = []
    for gi, gid, rel, ev in todo:
        text = tok.apply_chat_template(QC.dvm_messages(games[gi], rel), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        built.append((len(text), gi, gid, rel, ev, text))
    built.sort()
    t0 = time.time()
    f = open(out_path, 'a', encoding='utf-8')
    total = len(built)
    for b in range(0, total, args.batch):
        chunk = built[b:b + args.batch]
        enc = tok([x[5] for x in chunk], return_tensors='pt', padding=True,
                  truncation=True, max_length=4096, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        for k, (_, gi, gid, rel, ev, _) in enumerate(chunk):
            txt = tok.decode(out[k][enc.input_ids.shape[1]:], skip_special_tokens=True)
            dist = parse_dist(txt, games[gi]['n'])
            rec = {'game_idx': gi, 'game_id': gid, 'rel': rel, 'cut': ev, 'raw': txt,
                   'dist': {str(s): p for s, p in dist.items()}}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        f.flush()
        if (b // args.batch) % 10 == 0 or b + args.batch >= total:
            el = time.time() - t0
            print(f'{min(b + args.batch, total)}/{total} {el:.0f}s '
                  f'eta {el / max(1, b + len(chunk)) * (total - b - len(chunk)):.0f}s', flush=True)
    f.close()


if __name__ == '__main__':
    main()
