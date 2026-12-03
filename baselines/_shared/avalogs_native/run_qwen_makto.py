"""Run MaKTO-style binary evil-team probes with local Qwen3-4B on AvalonLogs.

For every checkpoint and seat, ask "Is Player k on the evil team (Morgana or the
Minion)?" and read P(yes) from the next-token logits.  Checkpoints are structural
events only (round ends or party-vote/quest phase boundaries); AvalonLogs has no
speech.  No paid API.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baselines._shared.avalogs_native.qwen_common as QC
from baselines._shared.avalogs_native.run_qwen_dvm import select_game_indices

MODEL = os.environ.get('QWEN_PATH', os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--mode', default='round_end', choices=['round_end', 'phase'])
    ap.add_argument('--splits', default='test,dev')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--max-len', type=int, default=4096)
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    games = QC.load_games(args.root)
    idx = select_game_indices(games, args.splits)
    rows = []
    for gi in idx:
        g = games[gi]
        for t in QC.checkpoint_rel_indices(g, args.mode):
            for seat in range(1, g['n'] + 1):
                rows.append((gi, t, seat))
    print(f'{args.mode} {args.splits}: {len(idx)} games, {len(rows)} probes', flush=True)
    if args.limit:
        rows = rows[:args.limit]

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=args.device,
                                                 trust_remote_code=True, attn_implementation='sdpa').eval()
    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in
               ['yes', 'Yes', ' yes', ' Yes', ' YES', 'YES']]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in
              ['no', 'No', ' no', ' No', ' NO', 'NO']]

    def text_of(row):
        gi, t, seat = row
        user = QC.makto_probe_user(games[gi], t, seat)
        return tok.apply_chat_template([{'role': 'system', 'content': QC.SYSTEM},
                                        {'role': 'user', 'content': user}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) + ' '

    built = [(len(text_of(r)), r, i) for i, r in enumerate(rows)]
    built.sort(key=lambda x: x[0])
    probs = np.full(len(rows), np.nan, dtype=np.float32)
    t0 = time.time()
    total = len(built)
    for b in range(0, total, args.batch):
        chunk = built[b:b + args.batch]
        enc = tok([text_of(r) for _, r, _ in chunk], return_tensors='pt', padding=True,
                  truncation=True, max_length=args.max_len, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        lp = torch.log_softmax(logits.float(), -1)
        py = torch.exp(torch.logsumexp(lp[:, yes_ids], -1))
        pn = torch.exp(torch.logsumexp(lp[:, no_ids], -1))
        vals = (py / (py + pn).clamp_min(1e-9)).cpu().numpy()
        for k, (_, _, orig) in enumerate(chunk):
            probs[orig] = vals[k]
        if (b // args.batch) % 20 == 0 or b + args.batch >= total:
            el = time.time() - t0
            print(f'{min(b + args.batch, total)}/{total} {el:.0f}s '
                  f'eta {el / max(1, b + len(chunk)) * (total - b - len(chunk)):.0f}s', flush=True)
    np.savez_compressed(args.out, p=probs,
                        gi=np.array([r[0] for r in rows], np.int32),
                        t=np.array([r[1] for r in rows], np.int32),
                        seat=np.array([r[2] for r in rows], np.int32))
    Path(str(args.out) + '.meta.json').write_text(json.dumps(
        {'mode': args.mode, 'splits': args.splits, 'n': len(rows), 'model': MODEL}, ensure_ascii=False) + '\n',
        encoding='utf-8')
    print('saved', args.out, 'elapsed', time.time() - t0, 's', flush=True)


if __name__ == '__main__':
    main()
