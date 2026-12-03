"""Optional local-Qwen zero-shot role predictor.

This module is deliberately NOT part of the main result.  The Thinker identity
head is the role predictor used by run_cv.py.  We provide this wrapper so that
the "use local Qwen for role prediction when needed" requirement is executable
and auditable, and so any future ensemble can be built on the same prompt.

It never calls a paid API: it loads a local HF checkpoint
(default Qwen/Qwen3-4B-Instruct-2507) and runs greedy decoding.
The zero-shot prompt is a proxy for Thinker's Listener/Presenter: Thinker's
official pipeline fine-tunes a Listener and a Presenter; this module simply
asks the instruction-tuned base model for a legal role assignment.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

MODEL = os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507')


def render_game(game, upto_release=None):
    lines = [f"Game: {game['n']} players, seats 1-{game['n']}. "
             f"Role set: {', '.join(game['role_set'])}. Quota: {game['quota']}."]
    seen = -1
    for e in game['events']:
        if e.get('release'):
            seen += 1
            if upto_release is not None and seen > upto_release:
                break
        k = e['kind']
        if k == 'proposal':
            lines.append(f"R{e.get('round')}: seat {e['seat']} proposed party {e['members']}.")
        elif k == 'party_vote':
            yes = [s for s, v in e.get('votes', {}).items() if v]
            no = [s for s, v in e.get('votes', {}).items() if not v]
            lines.append(f"R{e.get('round')}: party vote on {e.get('members')} -> yes {yes}, no {no}.")
        elif k == 'quest':
            lines.append(f"R{e.get('round')}: quest {e.get('members')} "
                         f"{'FAILED' if e.get('failed') else 'succeeded'}.")
        elif k == 'speech':
            lines.append(f"R{e.get('round')}: seat {e['seat']} says: {e.get('text', '')[:180]}")
        elif k == 'vote':
            lines.append(f"R{e.get('round')}: seat {e['seat']} voted seat {e['target']}.")
        elif k == 'exile' and e.get('seat'):
            lines.append(f"R{e.get('round')}: seat {e['seat']} was eliminated.")
        elif k == 'night_victim' and e.get('seat'):
            lines.append(f"R{e.get('round')}: seat {e['seat']} was killed at night.")
    return '\n'.join(lines)


def messages_for(game, upto_release=None):
    return [
        {'role': 'system',
         'content': 'You are an expert social-deduction player. Infer every player\'s hidden '
                    'role from the public game log. Return ONLY a JSON object mapping seat '
                    'number strings to role names.'},
        {'role': 'user',
         'content': render_game(game, upto_release)
                    + '\n\nReturn JSON only, e.g. {"1":"servant",...}. Use exactly the role names from the role set.'},
    ]


def parse_roles(text):
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return {}
    return {int(k): str(v) for k, v in obj.items() if str(k).isdigit()}


def load(model_path=MODEL, device='auto'):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    kwargs = dict(dtype=torch.bfloat16, trust_remote_code=True, attn_implementation='sdpa')
    if device == 'auto':
        kwargs['device_map'] = 'auto'
    else:
        kwargs['device_map'] = device
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval()
    return model, tok


def predict(model, tok, game, upto_release=None, max_new_tokens=200):
    msgs = messages_for(game, upto_release)
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors='pt').input_ids
    device = next(model.parameters()).device
    ids = ids.to(device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return parse_roles(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['avalon', 'mafia'], required=True)
    ap.add_argument('--indices', default='0,1,2', help='comma-separated game indices')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    games = [json.loads(line) for line in open(ROOT / f'data/xgame_{a.dataset}.jsonl', encoding='utf-8')]
    model, tok = load(a.model, a.device)
    with open(a.out, 'w', encoding='utf-8') as f:
        for gi in [int(x) for x in a.indices.split(',')]:
            g = games[gi]
            pred = predict(model, tok, g)
            true = {int(k): v for k, v in g['roles'].items()}
            rec = {'dataset': a.dataset, 'game_id': g['game_id'], 'gi': gi,
                   'pred': {str(k): v for k, v in sorted(pred.items())},
                   'true': g['roles'],
                   'seat_acc': float(np.mean([pred.get(s) == r for s, r in true.items()])) if pred else 0.0}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            print(json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
